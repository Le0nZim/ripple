#!/usr/bin/env python3
"""Draw RIPPLE's icon set: a fluorescent point with Doppler ripples trailing it.

The point is the tracked object (a neuron, a cell). The rings are ripples it sent out from
earlier positions: bunched up ahead of it, fading behind it, so the mark reads as motion.

Writes (committed, so users and the release build never need these tools):
  icons/ripple.svg                 master artwork on a full tile (Windows, Linux, website, app)
  icons/ripple-macos.svg           the same on Apple's icon grid (margin for the shadow)
  icons/ripple-small.svg           simplified for 16-32 px: two thick rings, no glow
  icons/ripple.png                 256 px: Linux launcher, app window
  icons/ripple-32.png, -16.png     app window and title bar
  icons/ripple.ico                 Windows, 16-256 px, every size drawn at that size
  icons/ripple.icns                macOS, 16-1024 px
  packaging/windows/wizard-*.bmp   Windows installer artwork at 100-250 % display scaling

Developer tool (needs cairosvg and Pillow):  python scripts/render_icons.py
"""

import io
from pathlib import Path

import cairosvg
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
ICONS = ROOT / "icons"
WINDOWS = ROOT / "packaging" / "windows"

TEAL = "#3BE8D8"
BLUE = "#4C8DF6"
NAVY_TOP = "#1D3166"
NAVY_MID = "#111E43"
NAVY_LOW = "#070B19"

ICO_SIZES = (16, 20, 24, 32, 40, 48, 64, 96, 128, 256)
ICNS_SIZES = (16, 32, 64, 128, 256, 512, 1024)
SMALL_MAX = 32
# Inno Setup 6 wizard images: (left panel, header) at 100, 125, 150, 175, 200, 225 and 250 %.
WIZARD_LARGE = ((164, 314), (192, 386), (246, 459), (273, 556), (328, 628), (355, 697), (410, 797))
WIZARD_SMALL = ((55, 55), (64, 68), (83, 80), (92, 97), (110, 106), (119, 123), (138, 140))


def f(v):
    return f"{v:.2f}"


def mark(cx, cy, u, small=False, gid="m"):
    """The point, its trail and its ripples around (cx, cy); u = one design unit (tile width / 960).

    Ripple k left the point k steps ago, so its centre lies k * step behind the point and its
    radius is k * r0: with step close to r0 the rings bunch up ahead and spread out behind.
    """
    dx, dy = 0.70710678, -0.70710678          # direction of travel: up and to the right
    # Two ripples. The larger one is centred on the tile, so the whole mark sits centred.
    if small:
        r0, step, widths, alphas, point_r, trail = 205 * u, 112 * u, (82 * u, 66 * u), (1.0, 0.92), 104 * u, 0
    else:
        r0, step, widths, alphas, point_r, trail = 188 * u, 104 * u, (40 * u, 32 * u), (1.0, 0.8), 54 * u, 300 * u
    px, py = cx + 2 * step * dx, cy + 2 * step * dy
    n = len(widths)
    lead = (px + (r0 - step) * n * 1.1 * dx, py + (r0 - step) * n * 1.1 * dy)
    back = (px - (r0 + step) * n * 1.05 * dx, py - (r0 + step) * n * 1.05 * dy)
    fade = "0.12" if small else "0"
    nx, ny = -dy, dx                            # across the direction of travel
    out = [f'<defs>'
           f'<linearGradient id="{gid}-ring" gradientUnits="userSpaceOnUse" x1="{f(back[0])}" y1="{f(back[1])}" '
           f'x2="{f(lead[0])}" y2="{f(lead[1])}">'
           f'<stop offset="0" stop-color="{BLUE}" stop-opacity="{fade}"/>'
           f'<stop offset="0.55" stop-color="{BLUE}" stop-opacity="0.42"/>'
           f'<stop offset="0.85" stop-color="{TEAL}" stop-opacity="0.9"/>'
           f'<stop offset="1" stop-color="{TEAL}" stop-opacity="1"/></linearGradient>'
           f'<linearGradient id="{gid}-trail" gradientUnits="userSpaceOnUse" x1="{f(px)}" y1="{f(py)}" '
           f'x2="{f(px - trail * dx)}" y2="{f(py - trail * dy)}">'
           f'<stop offset="0" stop-color="{TEAL}" stop-opacity="0.75"/>'
           f'<stop offset="1" stop-color="{BLUE}" stop-opacity="0"/></linearGradient>'
           f'<radialGradient id="{gid}-glow" gradientUnits="userSpaceOnUse" cx="{f(px)}" cy="{f(py)}" r="{f(point_r * 2.8)}">'
           f'<stop offset="0" stop-color="{TEAL}" stop-opacity="0.6"/>'
           f'<stop offset="0.5" stop-color="{TEAL}" stop-opacity="0.18"/>'
           f'<stop offset="1" stop-color="{TEAL}" stop-opacity="0"/></radialGradient>'
           f'</defs>']
    for k in range(n, 0, -1):
        rx, ry = px - k * step * dx, py - k * step * dy
        out.append(f'<circle cx="{f(rx)}" cy="{f(ry)}" r="{f(k * r0)}" fill="none" stroke="url(#{gid}-ring)" '
                   f'stroke-width="{f(widths[k - 1])}" stroke-opacity="{alphas[k - 1]}"/>')
    if trail:
        # A tapered streak behind the point: its path through the last frames.
        hx1, hy1 = px + nx * point_r * 0.92, py + ny * point_r * 0.92
        hx2, hy2 = px - nx * point_r * 0.92, py - ny * point_r * 0.92
        tx, ty = px - trail * dx, py - trail * dy
        out.append(f'<path d="M{f(hx1)},{f(hy1)} L{f(tx)},{f(ty)} L{f(hx2)},{f(hy2)} Z" fill="url(#{gid}-trail)"/>')
        out.append(f'<circle cx="{f(px)}" cy="{f(py)}" r="{f(point_r * 2.8)}" fill="url(#{gid}-glow)"/>')
    out.append(f'<circle cx="{f(px)}" cy="{f(py)}" r="{f(point_r)}" fill="#F2FFFD"/>')
    return "".join(out)


def tile(x, y, w, radius, gid="t"):
    return (f'<defs>'
            f'<linearGradient id="{gid}-bg" gradientUnits="userSpaceOnUse" x1="{f(x)}" y1="{f(y)}" x2="{f(x + w)}" y2="{f(y + w)}">'
            f'<stop offset="0" stop-color="{NAVY_TOP}"/><stop offset="0.5" stop-color="{NAVY_MID}"/>'
            f'<stop offset="1" stop-color="{NAVY_LOW}"/></linearGradient>'
            f'<radialGradient id="{gid}-hi" gradientUnits="userSpaceOnUse" cx="{f(x + 0.26 * w)}" cy="{f(y + 0.16 * w)}" r="{f(0.8 * w)}">'
            f'<stop offset="0" stop-color="#FFFFFF" stop-opacity="0.12"/>'
            f'<stop offset="1" stop-color="#FFFFFF" stop-opacity="0"/></radialGradient>'
            f'<clipPath id="{gid}-clip"><rect x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(w)}" rx="{f(radius)}"/></clipPath>'
            f'</defs>'
            f'<rect x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(w)}" rx="{f(radius)}" fill="url(#{gid}-bg)"/>'
            f'<rect x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(w)}" rx="{f(radius)}" fill="url(#{gid}-hi)"/>')


def icon_svg(inset, radius_ratio, small=False):
    w = 1024 - 2 * inset
    body = tile(inset, inset, w, radius_ratio * w)
    content = mark(512, 512, w / 960, small=small)
    border = (f'<rect x="{f(inset + 3)}" y="{f(inset + 3)}" width="{f(w - 6)}" height="{f(w - 6)}" '
              f'rx="{f(radius_ratio * w - 3)}" fill="none" stroke="#FFFFFF" stroke-opacity="0.08" stroke-width="6"/>')
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 1024 1024">'
            '<!-- RIPPLE: a fluorescent point with Doppler ripples trailing it (scripts/render_icons.py) -->'
            f'{body}<g clip-path="url(#t-clip)">{content}</g>{"" if small else border}</svg>')


def render(svg, width, height=None):
    png = cairosvg.svg2png(bytestring=svg.encode("utf-8"), output_width=width, output_height=height or width)
    return Image.open(io.BytesIO(png)).convert("RGBA")


def with_shadow(image):
    """Apple's grid leaves room for a soft shadow under the tile."""
    size = image.size[0]
    alpha = image.split()[3]
    shadow = Image.new("RGBA", image.size, (0, 0, 0, 0))
    mask = alpha.point(lambda a: int(a * 0.38)).filter(ImageFilter.GaussianBlur(size * 0.014))
    shadow.putalpha(mask)
    canvas = Image.new("RGBA", image.size, (0, 0, 0, 0))
    canvas.alpha_composite(shadow, (0, int(size * 0.012)))
    canvas.alpha_composite(image)
    return canvas


def wizard_large(w, h):
    """Left panel of the Windows installer: the mark large and cropped, the name below."""
    u = w / 210
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
           f'<defs><linearGradient id="bg" x1="0" y1="0" x2="0.35" y2="1">'
           f'<stop offset="0" stop-color="{NAVY_TOP}"/><stop offset="0.55" stop-color="{NAVY_MID}"/>'
           f'<stop offset="1" stop-color="{NAVY_LOW}"/></linearGradient></defs>'
           f'<rect width="{w}" height="{h}" fill="url(#bg)"/>'
           f'{mark(w * 0.5, h * 0.34, w / 700, gid="w")}'
           f'<text x="{f(w * 0.13)}" y="{f(h * 0.80)}" font-family="Noto Sans, DejaVu Sans, sans-serif" font-weight="700" '
           f'font-size="{f(26 * u)}" letter-spacing="{f(5 * u)}" fill="#FFFFFF">RIPPLE</text>'
           f'<text x="{f(w * 0.13)}" y="{f(h * 0.80 + 22 * u)}" font-family="Noto Sans, DejaVu Sans, sans-serif" '
           f'font-size="{f(10.5 * u)}" fill="#FFFFFF" fill-opacity="0.72">Point tracking for</text>'
           f'<text x="{f(w * 0.13)}" y="{f(h * 0.80 + 36 * u)}" font-family="Noto Sans, DejaVu Sans, sans-serif" '
           f'font-size="{f(10.5 * u)}" fill="#FFFFFF" fill-opacity="0.72">microscopy videos</text></svg>')
    return render(svg, w, h)


def wizard_small(w, h, icon):
    canvas = Image.new("RGBA", (w, h), (255, 255, 255, 255))
    side = int(min(w, h) * 0.86)
    canvas.alpha_composite(icon.resize((side, side), Image.LANCZOS), ((w - side) // 2, (h - side) // 2))
    return canvas


def main():
    full = icon_svg(inset=40, radius_ratio=0.22)
    macos = icon_svg(inset=100, radius_ratio=0.225)
    small = icon_svg(inset=0, radius_ratio=0.2, small=True)
    for name, svg in (("ripple.svg", full), ("ripple-macos.svg", macos), ("ripple-small.svg", small)):
        (ICONS / name).write_text(svg + "\n", encoding="utf-8")

    def at(size):
        return render(small if size <= SMALL_MAX else full, size)

    images = {size: at(size) for size in ICO_SIZES}
    images[256].save(ICONS / "ripple.png", optimize=True)
    images[32].save(ICONS / "ripple-32.png", optimize=True)
    images[16].save(ICONS / "ripple-16.png", optimize=True)
    images[256].save(ICONS / "ripple.ico", format="ICO", sizes=[(s, s) for s in ICO_SIZES],
                     append_images=[images[s] for s in ICO_SIZES if s != 256])

    mac = {size: with_shadow(render(macos, size)) for size in ICNS_SIZES}
    mac[1024].save(ICONS / "ripple.icns", format="ICNS", append_images=[mac[s] for s in ICNS_SIZES if s != 1024])

    WINDOWS.mkdir(parents=True, exist_ok=True)
    big_icon = render(full, 512)
    for i, ((lw, lh), (sw, sh)) in enumerate(zip(WIZARD_LARGE, WIZARD_SMALL)):
        scale = (100, 125, 150, 175, 200, 225, 250)[i]
        wizard_large(lw, lh).convert("RGB").save(WINDOWS / f"wizard-large-{scale}.bmp")
        wizard_small(sw, sh, big_icon).convert("RGB").save(WINDOWS / f"wizard-small-{scale}.bmp")
    print(f"Wrote the icon set to {ICONS} and the installer artwork to {WINDOWS}")


if __name__ == "__main__":
    main()
