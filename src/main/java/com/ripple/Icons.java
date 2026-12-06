package com.ripple;

import javax.swing.Icon;
import java.awt.BasicStroke;
import java.awt.Color;
import java.awt.Component;
import java.awt.Graphics;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.geom.Arc2D;
import java.awt.geom.Ellipse2D;
import java.awt.geom.Line2D;
import java.awt.geom.Path2D;
import java.awt.geom.RoundRectangle2D;

/**
 * Small vector icons drawn with Java2D on a 24-unit grid, sharp at any size and display scale.
 *
 * <p>They replace symbol characters such as a check mark or a play triangle: the Windows UI
 * fonts do not have those characters, and Java does not fall back to another font for them,
 * so on Windows they appeared as empty boxes.
 */
final class Icons {

    enum Kind {
        PLAY, PAUSE, CHECK, CROSS, WARNING, INFO, ANCHOR, EYE, NOTE, BOLT, FOLDER, ARROW_RIGHT, PALETTE,
        RESIZE, STOPWATCH, MENU, GEAR, SCISSORS
    }

    private Icons() {
    }

    /** An icon of the given size in pixels; a null color paints in the component's foreground color. */
    static Icon of(Kind kind, int size, Color color) {
        return new VectorIcon(kind, size, color);
    }

    private static final class VectorIcon implements Icon {
        private final Kind kind;
        private final int size;
        private final Color color;

        VectorIcon(Kind kind, int size, Color color) {
            this.kind = kind;
            this.size = size;
            this.color = color;
        }

        @Override
        public int getIconWidth() {
            return size;
        }

        @Override
        public int getIconHeight() {
            return size;
        }

        @Override
        public void paintIcon(Component c, Graphics g0, int x, int y) {
            Graphics2D g = (Graphics2D) g0.create();
            g.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
            g.setRenderingHint(RenderingHints.KEY_STROKE_CONTROL, RenderingHints.VALUE_STROKE_PURE);
            Color paint = color != null ? color : c != null ? c.getForeground() : Color.WHITE;
            if (c != null && !c.isEnabled()) {
                paint = new Color(paint.getRed(), paint.getGreen(), paint.getBlue(), paint.getAlpha() / 2);
            }
            g.setColor(paint);
            g.translate(x, y);
            g.scale(size / 24.0, size / 24.0);
            g.setStroke(new BasicStroke(2f, BasicStroke.CAP_ROUND, BasicStroke.JOIN_ROUND));
            draw(g);
            g.dispose();
        }

        private void draw(Graphics2D g) {
            switch (kind) {
                case PLAY:
                    g.fill(polygon(7, 4.5, 19.5, 12, 7, 19.5));
                    break;
                case PAUSE:
                    g.fill(new RoundRectangle2D.Double(6, 5, 4.2, 14, 1.6, 1.6));
                    g.fill(new RoundRectangle2D.Double(13.8, 5, 4.2, 14, 1.6, 1.6));
                    break;
                case CHECK:
                    g.setStroke(new BasicStroke(2.6f, BasicStroke.CAP_ROUND, BasicStroke.JOIN_ROUND));
                    g.draw(polyline(4.5, 12.5, 9.5, 17.5, 19.5, 6.5));
                    break;
                case CROSS:
                    g.setStroke(new BasicStroke(2.4f, BasicStroke.CAP_ROUND, BasicStroke.JOIN_ROUND));
                    g.draw(new Line2D.Double(6, 6, 18, 18));
                    g.draw(new Line2D.Double(18, 6, 6, 18));
                    break;
                case WARNING:
                    g.draw(polygon(12, 3, 22, 20.5, 2, 20.5));
                    g.draw(new Line2D.Double(12, 9.5, 12, 14));
                    g.fill(new Ellipse2D.Double(10.8, 16.3, 2.4, 2.4));
                    break;
                case INFO:
                    g.draw(new Ellipse2D.Double(3, 3, 18, 18));
                    g.draw(new Line2D.Double(12, 11, 12, 16.5));
                    g.fill(new Ellipse2D.Double(10.8, 6.6, 2.4, 2.4));
                    break;
                case ANCHOR:
                    g.draw(new Ellipse2D.Double(10, 2.5, 4, 4));
                    g.draw(new Line2D.Double(12, 6.5, 12, 21));
                    g.draw(new Line2D.Double(8, 10, 16, 10));
                    g.draw(new Arc2D.Double(5, 7, 14, 14, 180, 180, Arc2D.OPEN));
                    break;
                case EYE: {
                    Path2D.Double eye = new Path2D.Double();
                    eye.moveTo(2, 12);
                    eye.quadTo(12, 2.5, 22, 12);
                    eye.quadTo(12, 21.5, 2, 12);
                    eye.closePath();
                    g.draw(eye);
                    g.fill(new Ellipse2D.Double(8.8, 8.8, 6.4, 6.4));
                    break;
                }
                case NOTE:
                    g.draw(polygon(4, 20, 5, 15, 16, 4, 20, 8, 9, 19));
                    g.draw(new Line2D.Double(13.5, 6.5, 17.5, 10.5));
                    break;
                case BOLT:
                    g.fill(polygon(13.5, 2, 4.5, 13.5, 11, 13.5, 10, 22, 19.5, 10, 13, 10));
                    break;
                case FOLDER:
                    g.draw(polyline(3, 7, 3, 19, 21, 19, 21, 9, 11.5, 9, 9.5, 6, 3, 6, 3, 7));
                    break;
                case ARROW_RIGHT:
                    g.draw(new Line2D.Double(4, 12, 19, 12));
                    g.draw(polyline(13, 6, 19, 12, 13, 18));
                    break;
                case PALETTE:
                    g.draw(new Ellipse2D.Double(3, 3, 18, 18));
                    g.fill(new Ellipse2D.Double(6.8, 8.2, 3, 3));
                    g.fill(new Ellipse2D.Double(10.5, 5.8, 3, 3));
                    g.fill(new Ellipse2D.Double(14.2, 8.2, 3, 3));
                    g.fill(new Ellipse2D.Double(13.2, 13.5, 3.4, 3.4));
                    break;
                case RESIZE:
                    g.draw(new Line2D.Double(6, 6, 18, 18));
                    g.draw(polyline(18, 11, 18, 18, 11, 18));
                    g.draw(polyline(6, 13, 6, 6, 13, 6));
                    break;
                case STOPWATCH:
                    g.draw(new Ellipse2D.Double(4.5, 5.5, 15, 15));
                    g.draw(new Line2D.Double(12, 13, 12, 9));
                    g.draw(new Line2D.Double(9.5, 2.5, 14.5, 2.5));
                    break;
                case MENU:
                    g.draw(new Line2D.Double(4, 6.5, 20, 6.5));
                    g.draw(new Line2D.Double(4, 12, 20, 12));
                    g.draw(new Line2D.Double(4, 17.5, 20, 17.5));
                    break;
                case GEAR:
                    g.draw(new Ellipse2D.Double(8.5, 8.5, 7, 7));
                    g.draw(new Ellipse2D.Double(5, 5, 14, 14));
                    g.setStroke(new BasicStroke(2.6f, BasicStroke.CAP_ROUND, BasicStroke.JOIN_ROUND));
                    for (int i = 0; i < 8; i++) {
                        double a = Math.PI / 4 * i;
                        g.draw(new Line2D.Double(12 + 7.5 * Math.cos(a), 12 + 7.5 * Math.sin(a),
                            12 + 10 * Math.cos(a), 12 + 10 * Math.sin(a)));
                    }
                    break;
                case SCISSORS:
                    g.draw(new Ellipse2D.Double(3, 3.5, 6, 6));
                    g.draw(new Ellipse2D.Double(3, 14.5, 6, 6));
                    g.draw(new Line2D.Double(8.2, 8.2, 20, 18));
                    g.draw(new Line2D.Double(8.2, 15.8, 20, 6));
                    break;
                default:
                    break;
            }
        }
    }

    private static Path2D.Double polygon(double... xy) {
        Path2D.Double p = polyline(xy);
        p.closePath();
        return p;
    }

    private static Path2D.Double polyline(double... xy) {
        Path2D.Double p = new Path2D.Double();
        p.moveTo(xy[0], xy[1]);
        for (int i = 2; i + 1 < xy.length; i += 2) {
            p.lineTo(xy[i], xy[i + 1]);
        }
        return p;
    }
}
