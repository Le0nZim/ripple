package com.ripple;

import javax.swing.JComponent;
import java.awt.BasicStroke;
import java.awt.Color;
import java.awt.Dimension;
import java.awt.Font;
import java.awt.FontMetrics;
import java.awt.Graphics;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.geom.Path2D;
import java.util.List;

/**
 * The order in which the annotator worked through the video: the frame on screen over
 * time (line), with first clicks, corrections, completed tracks and undos marked.
 */
final class ActivityTimeline extends JComponent {

    static final Color SEED = new Color(0x4C8DF6);
    static final Color CORRECTION = new Color(0xF2994A);
    static final Color COMPLETE = new Color(0x27AE60);
    static final Color UNDO = new Color(0xEB5757);

    private final Color text;
    private final Color grid;
    private final Color line;
    private ActivityStats stats;

    ActivityTimeline(Color background, Color text, Color grid, Color line) {
        this.text = text;
        this.grid = grid;
        this.line = line;
        setBackground(background);
        setOpaque(true);
        setPreferredSize(new Dimension(760, 240));
    }

    void setStats(ActivityStats stats) {
        this.stats = stats;
        repaint();
    }

    @Override
    protected void paintComponent(Graphics g0) {
        Graphics2D g = (Graphics2D) g0.create();
        g.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
        g.setColor(getBackground());
        g.fillRect(0, 0, getWidth(), getHeight());
        g.setFont(getFont().deriveFont(Font.PLAIN, 11f));
        FontMetrics fm = g.getFontMetrics();
        int left = 56;
        int right = 14;
        int top = 26;
        int bottom = 30;
        int w = Math.max(10, getWidth() - left - right);
        int h = Math.max(10, getHeight() - top - bottom);
        if (stats == null || stats.path.isEmpty()) {
            g.setColor(text);
            String msg = "Nothing recorded yet: open a video and annotate.";
            g.drawString(msg, (getWidth() - fm.stringWidth(msg)) / 2, getHeight() / 2);
            g.dispose();
            return;
        }
        double tMax = Math.max(1, stats.wallSeconds);
        int fMax = Math.max(1, stats.maxFrame);

        // Grid and axes: time across (minutes or seconds), frame up (1-based, as shown in RIPPLE).
        g.setColor(grid);
        g.drawRect(left, top, w, h);
        boolean minutes = tMax >= 180;
        for (int i = 0; i <= 5; i++) {
            int x = left + (int) Math.round(w * i / 5.0);
            double tv = tMax * i / 5.0;
            String label = minutes ? String.format("%.0f min", tv / 60) : String.format("%.0f s", tv);
            g.setColor(grid);
            g.drawLine(x, top, x, top + h);
            g.setColor(text);
            g.drawString(label, Math.min(x - fm.stringWidth(label) / 2, getWidth() - fm.stringWidth(label) - 2),
                top + h + fm.getAscent() + 4);
            int y = top + h - (int) Math.round(h * i / 5.0);
            String frame = String.valueOf(1 + Math.round(fMax * i / 5.0));
            g.setColor(grid);
            g.drawLine(left, y, left + w, y);
            g.setColor(text);
            g.drawString(frame, left - fm.stringWidth(frame) - 6, y + fm.getAscent() / 2 - 1);
        }
        g.drawString("frame", 4, top - 8);

        // The frame on screen: a step line (the frame stays until the next change).
        Path2D.Double p = new Path2D.Double();
        List<ActivityStats.Mark> path = stats.path;
        for (int i = 0; i < path.size(); i++) {
            double x = left + w * path.get(i).seconds / tMax;
            double y = top + h - h * (double) path.get(i).frame / fMax;
            if (i == 0) {
                p.moveTo(x, y);
            } else {
                p.lineTo(x, top + h - h * (double) path.get(i - 1).frame / fMax);
                p.lineTo(x, y);
            }
        }
        g.setColor(line);
        g.setStroke(new BasicStroke(1.2f));
        g.draw(p);

        for (ActivityStats.Mark m : stats.marks) {
            int x = left + (int) Math.round(w * m.seconds / tMax);
            int y = top + h - (int) Math.round(h * (double) m.frame / fMax);
            drawMark(g, m.kind, x, y);
        }

        // Legend.
        int lx = left;
        for (String[] item : new String[][]{{"seed", "first click"}, {"correction", "correction"},
                {"complete", "track completed"}, {"undo", "undo"}}) {
            drawMark(g, item[0], lx + 5, top - 13);
            g.setColor(text);
            g.drawString(item[1], lx + 14, top - 9);
            lx += 26 + fm.stringWidth(item[1]);
        }
        g.dispose();
    }

    private static void drawMark(Graphics2D g, String kind, int x, int y) {
        switch (kind) {
            case "seed":
                g.setColor(SEED);
                g.fillOval(x - 4, y - 4, 9, 9);
                break;
            case "correction":
                g.setColor(CORRECTION);
                g.fillOval(x - 4, y - 4, 9, 9);
                break;
            case "complete":
                g.setColor(COMPLETE);
                g.fillPolygon(new int[]{x, x + 5, x, x - 5}, new int[]{y - 5, y, y + 5, y}, 4);
                break;
            case "undo":
                g.setColor(UNDO);
                g.setStroke(new BasicStroke(2f));
                g.drawLine(x - 4, y - 4, x + 4, y + 4);
                g.drawLine(x - 4, y + 4, x + 4, y - 4);
                g.setStroke(new BasicStroke(1.2f));
                break;
            default:
                break;
        }
    }
}
