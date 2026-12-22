
"""Extract unique embedded images from a PDF."""

import json
from pathlib import Path

import pymupdf


PDF_PATH = Path("Sound.pdf")
OUTPUT_DIR = Path("static/images/sound/extracted")


def extract_pdf_images():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    doc = pymupdf.open(PDF_PATH)

    # Store unique image references and the pages where they occur.
    image_records = {}

    for page_number, page in enumerate(doc, start=1):

        images = page.get_images(full=True)

        for image_info in images:
            xref = image_info[0]

            if xref not in image_records:
                image_records[xref] = {
                    "xref": xref,
                    "pages": [],
                    "width": image_info[2],
                    "height": image_info[3],
                }

            if page_number not in image_records[xref]["pages"]:
                image_records[xref]["pages"].append(page_number)

    manifest = []

    for index, record in enumerate(image_records.values(), start=1):

        try:
            image_data = doc.extract_image(record["xref"])

            extension = image_data["ext"]
            filename = f"image_{index:03d}.{extension}"

            output_path = OUTPUT_DIR / filename
            output_path.write_bytes(image_data["image"])

            manifest.append({
                **record,
                "filename": filename,
                "path": str(output_path),
                "extension": extension,
                "size_bytes": len(image_data["image"]),
            })

            print(
                f"Extracted {filename} | "
                f"{record['width']}x{record['height']} | "
                f"Pages: {record['pages']}"
            )

        except Exception as error:
            print(f"Could not extract xref {record['xref']}: {error}")

    manifest_path = OUTPUT_DIR / "manifest.json"

    with manifest_path.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=4)

    doc.close()

    print("\n========== EXTRACTION SUMMARY ==========")
    print("Unique images found:", len(image_records))
    print("Images extracted:", len(manifest))
    print("Output folder:", OUTPUT_DIR)
    print("Manifest:", manifest_path)


if __name__ == "__main__":
    extract_pdf_images()
