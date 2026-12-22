
"""Create a contact sheet of extracted PDF images."""

from pathlib import Path
from PIL import Image, ImageDraw

INPUT_DIR = Path("static/images/sound/extracted")
OUTPUT_FILE = Path("static/images/sound/contact_sheet.jpg")

THUMB_WIDTH = 180
THUMB_HEIGHT = 150
LABEL_HEIGHT = 30
COLUMNS = 4

image_files = sorted(
    [
        path for path in INPUT_DIR.iterdir()
        if path.suffix.lower() in [".png", ".jpg", ".jpeg"]
    ]
)

rows = (len(image_files) + COLUMNS - 1) // COLUMNS

sheet = Image.new(
    "RGB",
    (COLUMNS * THUMB_WIDTH, rows * (THUMB_HEIGHT + LABEL_HEIGHT)),
    "white"
)

draw = ImageDraw.Draw(sheet)

for index, image_path in enumerate(image_files):
    try:
        img = Image.open(image_path).convert("RGB")
        img.thumbnail((THUMB_WIDTH - 10, THUMB_HEIGHT - 10))

        x = (index % COLUMNS) * THUMB_WIDTH
        y = (index // COLUMNS) * (THUMB_HEIGHT + LABEL_HEIGHT)

        paste_x = x + (THUMB_WIDTH - img.width) // 2
        paste_y = y + (THUMB_HEIGHT - img.height) // 2

        sheet.paste(img, (paste_x, paste_y))

        draw.text(
            (x + 5, y + THUMB_HEIGHT + 5),
            image_path.name,
            fill="black"
        )

    except Exception as error:
        print(f"Could not process {image_path.name}: {error}")

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
sheet.save(OUTPUT_FILE, quality=90)

print("Contact sheet created:", OUTPUT_FILE)
print("Images processed:", len(image_files))
