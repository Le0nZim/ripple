#!/usr/bin/env python3
"""Render the RIPPLE icon set from icons/ripple.svg and icons/ripple-small.svg.

Outputs (committed, so users never need these tools):
  icons/ripple.png      256 px, Linux .desktop launcher, macOS launcher, app window
  icons/ripple-32.png   32 px, app window/taskbar
  icons/ripple-16.png   16 px, app window title bar
  icons/ripple.ico      16-256 px, Windows desktop shortcut

Sizes up to 32 px use the simplified ripple-small.svg so the shapes stay sharp.

Requires cairosvg and Pillow (developer tools only):
  python scripts/render_icons.py
"""

import io
from pathlib import Path

import cairosvg
from PIL import Image

ICONS = Path(__file__).resolve().parent.parent / "icons"
ICO_SIZES = (16, 24, 32, 48, 64, 128, 256)
SMALL_MAX = 32


def render(size):
    source = ICONS / ("ripple-small.svg" if size <= SMALL_MAX else "ripple.svg")
    png = cairosvg.svg2png(url=str(source), output_width=size, output_height=size)
    return Image.open(io.BytesIO(png)).convert("RGBA")


def main():
    images = {size: render(size) for size in ICO_SIZES}
    images[256].save(ICONS / "ripple.png", optimize=True)
    images[32].save(ICONS / "ripple-32.png", optimize=True)
    images[16].save(ICONS / "ripple-16.png", optimize=True)
    largest = images[ICO_SIZES[-1]]
    largest.save(ICONS / "ripple.ico", format="ICO",
                 sizes=[(s, s) for s in ICO_SIZES],
                 append_images=[images[s] for s in ICO_SIZES[:-1]])
    print(f"Wrote icon set to {ICONS}")


if __name__ == "__main__":
    main()
