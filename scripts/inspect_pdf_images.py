
import fitz

PDF_PATH = "Sound.pdf"

doc = fitz.open(PDF_PATH)

total_images = 0
total_drawings = 0

print("PDF:", PDF_PATH)
print("Total pages:", len(doc))

for page_number, page in enumerate(doc, start=1):

    images = page.get_images(full=True)
    drawings = page.get_drawings()

    total_images += len(images)
    total_drawings += len(drawings)

    if images or drawings:
        print(f"\nPage {page_number}")
        print("Embedded images:", len(images))
        print("Vector drawings:", len(drawings))

print("\n========== SUMMARY ==========")
print("Total embedded images:", total_images)
print("Total vector drawings:", total_drawings)

doc.close()
