"""Write the Aleron mark: a wing with its aileron (the small movable surface at a wing's trailing edge).

Writes the file icons (light and dark themes), the extension icon (PNG, needs PyMuPDF) and the logo tile.
The wordmarks, docs/images/aleron-wordmark*.svg, are drawn separately; edit their colours by hand.
Run from anywhere: python editors/vscode/make_icons.py
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent

# Light themes, dark themes, and the tile behind the white mark.
WING, AILERON = "#4350C4", "#FF7A55"
WING_ON_DARK, AILERON_ON_DARK = "#97A3FF", "#FF9C7C"
TILE, AILERON_ON_TILE = "#2F389A", "#FFA587"

# On a 64x64 grid: the wing, then the aileron.
MARK = (
    "M11.5 26.5C32 21 54 15.5 63 1C56.57 18.55 49.11 26.13 28.48 36.99Q26.89 37.83 26.38 39.56L21.88 54.98C15.65 57.65 8.7 60.15 1 62.5Z",
    "M30.42 40.72C49.42 30.72 57.5 26 63 11C62.24 27.72 50.51 41.55 26.92 52.72Z",
)
# The same mark for 16px, with a wider gap so that the two parts do not run together.
MARK_SMALL = (
    "M11.5 26.5C32 21 54 15.5 63 1C56.25 19.4 49.35 25.57 27.64 37Q26.04 37.84 25.54 39.57L20.56 56.64C14.67 58.8 8.16 60.75 1 62.5Z",
    "M30.59 41.55C49.59 31.55 57.5 29 63 14C62.24 30.34 50.51 44.08 26.92 54.12Z",
)

# The tile, as a path: MuPDF draws the corners of a rounded <rect> as chamfers.
ROUNDED = "M14 0H50C57.73 0 64 6.27 64 14V50C64 57.73 57.73 64 50 64H14C6.27 64 0 57.73 0 50V14C0 6.27 6.27 0 14 0Z"


def draw(mark, wing, aileron):
    return f'<path d="{mark[0]}" fill="{wing}"/><path d="{mark[1]}" fill="{aileron}"/>'


def file_icon(wing, aileron):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">{draw(MARK_SMALL, wing, aileron)}</svg>\n'


def logo():
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
            f'<path d="{ROUNDED}" fill="{TILE}"/>'
            f'<g transform="translate(11 11) scale(.656)">{draw(MARK, "#FFFFFF", AILERON_ON_TILE)}</g></svg>\n')


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print("wrote", path.relative_to(ROOT))


write(HERE / "icons" / "aleron-light.svg", file_icon(WING, AILERON))                # used with light themes
write(HERE / "icons" / "aleron-dark.svg", file_icon(WING_ON_DARK, AILERON_ON_DARK))  # used with dark themes
write(ROOT / "docs" / "images" / "aleron-logo.svg", logo())

try:
    import pymupdf
except ImportError:
    print("PyMuPDF is not installed: images/icon.png was not updated")
else:
    page = pymupdf.open("svg", logo().encode())[0]
    png = HERE / "images" / "icon.png"
    png.parent.mkdir(exist_ok=True)
    scale = 256 / page.rect.width
    page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=True).save(png)
    print("wrote", png.relative_to(ROOT))
