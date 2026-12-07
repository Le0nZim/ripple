package com.ripple;

/**
 * Represents an anchor point within a trajectory at a specific temporal frame.
 * An anchor point defines a spatial-temporal constraint used in trajectory optimization.
 */
public class Anchor {
    public final int frame;  // Zero-indexed temporal frame identifier
    public final int x;       // Horizontal pixel coordinate
    public final int y;       // Vertical pixel coordinate
    /**
     * True for a position that came from another tracker's file. It holds the
     * track like a click does, but it is not a correction the user made: a
     * click on its frame replaces it without asking.
     */
    public final boolean imported;
    
    public Anchor(int frame, int x, int y) {
        this(frame, x, y, false);
    }
    
    public Anchor(int frame, int x, int y, boolean imported) {
        this.frame = frame;
        this.x = x;
        this.y = y;
        this.imported = imported;
    }
    
    public Anchor(Anchor other) {
        this(other.frame, other.x, other.y, other.imported);
    }
    
    @Override
    public boolean equals(Object obj) {
        if (this == obj) return true;
        if (!(obj instanceof Anchor)) return false;
        Anchor other = (Anchor) obj;
        return frame == other.frame && x == other.x && y == other.y;
    }
    
    @Override
    public int hashCode() {
        return frame * 31 * 31 + x * 31 + y;
    }
    
    @Override
    public String toString() {
        return String.format("Anchor(frame=%d, x=%d, y=%d)", frame, x, y);
    }
}