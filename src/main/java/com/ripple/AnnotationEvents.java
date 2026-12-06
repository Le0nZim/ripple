package com.ripple;

import org.json.JSONObject;

import java.util.List;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.function.Supplier;

/**
 * What the annotator does in RIPPLE (open a video, click a track, change frame,
 * correct, save, ...), broadcast to listeners: the activity log and the tutorial.
 *
 * Each event carries its own fields plus a snapshot of the view state at that
 * moment (frame, selected track, zoom, pan, brightness), taken from the state
 * provider the window registers.
 */
public final class AnnotationEvents {

    /** Event type names, as written in activity logs. */
    public static final class Type {
        public static final String SESSION_START = "session_start";
        public static final String SESSION_END = "session_end";
        public static final String VIDEO_OPENED = "video_opened";
        public static final String FLOW_READY = "flow_ready";
        public static final String FRAME_CHANGED = "frame_changed";
        public static final String PLAYBACK = "playback";
        public static final String VIEW_CHANGED = "view_changed";
        public static final String DISPLAY_CHANGED = "display_changed";
        public static final String TRACK_CREATED = "track_created";
        public static final String TRACK_SELECTED = "track_selected";
        public static final String POINT_ADDED = "point_added";
        public static final String TRACK_UPDATED = "track_updated";
        public static final String SUGGESTION_SHOWN = "suggestion_shown";
        public static final String SUGGESTION_FOLLOWED = "suggestion_followed";
        public static final String REVIEW_JUMP = "review_jump";
        public static final String OCCLUSION_SAVED = "occlusion_saved";
        public static final String TRIM_APPLIED = "trim_applied";
        /** Divide, Split, Join, Swap or a removed mother link (operation names which). */
        public static final String TRACK_EDITED = "track_edited";
        public static final String TRACK_COMPLETED = "track_completed";
        public static final String TRACK_RESUMED = "track_resumed";
        public static final String TRACKS_DELETED = "tracks_deleted";
        public static final String LABEL_SET = "label_set";
        public static final String NOTE_SET = "note_set";
        public static final String UNDO = "undo";
        public static final String REDO = "redo";
        public static final String ANNOTATIONS_SAVED = "annotations_saved";
        public static final String ANNOTATIONS_IMPORTED = "annotations_imported";
        public static final String SETTING_CHANGED = "setting_changed";
        public static final String CLIP_SWITCHED = "clip_switched";
        public static final String EXPORTED = "exported";
        public static final String TUTORIAL = "tutorial";
        /** RIPPLE became, or stopped being, the active window (state: gained or lost). */
        public static final String FOCUS = "focus";
        public static final String HELP_OPENED = "help_opened";

        private Type() {
        }
    }

    /** One thing that happened. */
    public static final class Event {
        public final String type;
        /** Wall-clock time (ms since 1970). */
        public final long timeMs;
        /** Monotonic time (ns), for exact intervals between events. */
        public final long nanos;
        /** Event-specific fields. */
        public final JSONObject data;
        /** View state when the event happened (may be empty). */
        public final JSONObject state;

        Event(String type, long timeMs, long nanos, JSONObject data, JSONObject state) {
            this.type = type;
            this.timeMs = timeMs;
            this.nanos = nanos;
            this.data = data;
            this.state = state;
        }

        public String getString(String key) {
            return data.optString(key, null);
        }

        public int getInt(String key, int fallback) {
            return data.optInt(key, fallback);
        }
    }

    public interface Listener {
        void onEvent(Event event);
    }

    private final List<Listener> listeners = new CopyOnWriteArrayList<>();
    private volatile Supplier<JSONObject> stateProvider = JSONObject::new;

    public void addListener(Listener listener) {
        listeners.add(listener);
    }

    public void removeListener(Listener listener) {
        listeners.remove(listener);
    }

    public void setStateProvider(Supplier<JSONObject> provider) {
        this.stateProvider = provider == null ? JSONObject::new : provider;
    }

    /**
     * Broadcasts an event. Fields are key, value pairs; null values are written as
     * JSON null. A listener that throws does not stop the others or the caller.
     */
    public Event emit(String type, Object... keyValues) {
        JSONObject data = new JSONObject();
        for (int i = 0; i + 1 < keyValues.length; i += 2) {
            Object value = keyValues[i + 1];
            data.put(String.valueOf(keyValues[i]), value == null ? JSONObject.NULL : value);
        }
        JSONObject state;
        try {
            state = stateProvider.get();
        } catch (RuntimeException e) {
            state = new JSONObject();
        }
        Event event = new Event(type, System.currentTimeMillis(), System.nanoTime(), data,
            state == null ? new JSONObject() : state);
        for (Listener listener : listeners) {
            try {
                listener.onEvent(event);
            } catch (RuntimeException e) {
                System.err.println("[RIPPLE] " + listener.getClass().getSimpleName() + " failed on " + type + ": " + e);
            }
        }
        return event;
    }
}
