"""Stage 0. Extract page text, tables and diagrams from the professor's manual."""

import argparse
import hashlib
from pathlib import Path

import csv
import pymupdf

from app.config import FIGURES_BY_PAGE, DOC_ID, EXTRACTION, MANUAL, fingerprint, save_json


def extract_rows(page, table):
    """Read the PDF text inside each detected cell, preserving word boundaries."""
    rows = []
    for row in table.rows:
        values = [" ".join(page.get_textbox(cell).split()) if cell else "" for cell in row.cells]
        if any(value.strip("- ") for value in values):
            rows.append(values)
    return rows


def markdown_table(rows):
    def line(values):
        return "| " + " | ".join(value.replace("|", r"\|") for value in values) + " |"

    return "\n".join([line(rows[0]), line(["---"] * len(rows[0])), *map(line, rows[1:])])


def extract_manual(pdf=MANUAL, output=EXTRACTION):
    """Write the source records that later stages use for search and citations."""
    for folder in ("page_texts", "tables", "images"):
        (output / folder).mkdir(parents=True, exist_ok=True)

    source = {"document_id": DOC_ID, "document_sha256": fingerprint(pdf)}
    texts, tables, images = [], [], []
    with pymupdf.open(pdf) as document:
        for number, page in enumerate(document, 1):
            metadata = {**source, "page": number}
            text = page.get_text("text", sort=True).strip()
            text_id = f"page_{number:02d}_text"
            texts.append({**metadata, "element_id": text_id, "modality": "text", "text": text})
            (output / "page_texts" / f"page_{number:02d}.txt").write_text(text, encoding="utf-8")

            for rank, table in enumerate(page.find_tables().tables, 1):
                rows = extract_rows(page, table)
                if len(rows) < 2:
                    raise ValueError(f"Unreadable table {rank} on page {number}")
                table_id = f"p{number:02d}_table_{rank:02d}"
                markdown = markdown_table(rows)
                with (output / "tables" / f"{table_id}.csv").open("w", newline="", encoding="utf-8") as stream:
                    csv.writer(stream).writerows(rows)
                (output / "tables" / f"{table_id}.md").write_text(markdown, encoding="utf-8")
                tables.append({
                    **metadata, "element_id": table_id, "modality": "table",
                    "bbox": list(table.bbox), "rows": rows, "text": markdown,
                })

            for rank, image in enumerate(page.get_images(full=True), 1):
                xref = image[0]
                payload = document.extract_image(xref)
                if not payload:
                    continue
                image_id = f"p{number:02d}_image_{rank:02d}"
                filename = f"{image_id}.{payload['ext']}"
                image_bytes = payload["image"]
                (output / "images" / filename).write_bytes(image_bytes)
                # La couverture est une illustration et reste hors de l’index visuel.
                figure_id = FIGURES_BY_PAGE.get(number)
                images.append({
                    **metadata, "element_id": image_id,
                    "modality": "schema" if figure_id else "illustration",
                    "figure_id": figure_id,
                    "image_path": (Path(output.name) / "images" / filename).as_posix(),
                    "image_sha256": hashlib.sha256(image_bytes).hexdigest(),
                    "rectangles": [list(rectangle) for rectangle in page.get_image_rects(xref)],
                    "xref": xref,
                })

    save_json(output / "texts.json", texts)
    save_json(output / "tables.json", tables)
    save_json(output / "images.json", images)
    return {"pages": len(texts), "tables": len(tables), "images": len(images),
            "diagrams": sum(image["modality"] == "schema" for image in images)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=EXTRACTION)
    args = parser.parse_args()
    print(extract_manual(output=args.output.resolve()))


if __name__ == "__main__":
    main()
