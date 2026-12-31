"""Draw the application's three overlapping chart outlines for the Windows icon."""

import sys
from pathlib import Path

from PIL import Image, ImageDraw

if __name__ == "__main__":
    path = Path(sys.argv[1])
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGBA", (256, 256))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((0, 0, 255, 255), radius=52, fill="#172f38")
    for x, y, color in [(37, 100, "#4bada5"), (104, 100, "#e8faf6"), (70, 40, "#84e4c2")]:
        draw.ellipse((x, y, x + 114, y + 114), outline=color, width=12)
    image.save(path, sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128, 256)])
