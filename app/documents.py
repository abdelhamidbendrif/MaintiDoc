"""Private PDF ingestion and search using the same embedding models as the SAN manual."""

import hashlib
import json
import math
import os
import re
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from uuid import uuid4

from app import config
from app.retrieval import normalize
from app.document_evidence import explicit_pages, led_codes, led_rows, reference_headings, screw_counts

MAX_BYTES = int(os.getenv("MAINTIDOC_PDF_MAX_BYTES", 12 * 1024 * 1024))
MAX_PAGES = int(os.getenv("MAINTIDOC_PDF_MAX_PAGES", 50))
MAX_CHUNKS = 180
MAX_FIGURES = 12
STEP_TIMEOUT = 420
SUMMARY = re.compile(r"\b(resum\w*|synthese|summari[sz]\w*|summary|overview)\b")
ERRORS = {
    "invalid": "PDF endommagé ou format non reconnu.",
    "encrypted": "Ce PDF est protégé par un mot de passe. Importez une copie déverrouillée.",
    "pages": f"Le PDF doit contenir entre 1 et {MAX_PAGES} pages.",
    "scanned": "Ce PDF ne contient pas de texte exploitable. Ajoutez une couche OCR avant de le joindre.",
    "complex": "Le PDF contient une page trop complexe pour le traitement local.",
    "index": "L’indexation a échoué. Vérifiez que les modèles de recherche sont disponibles puis réessayez.",
    "timeout": "Le traitement du PDF a dépassé le délai. Réessayez avec un document plus petit.",
}


class DocumentError(ValueError):
    def __init__(self, code):
        self.code = code
        super().__init__(ERRORS[code])


def chunks(text, size=1700):
    """Keep complete lines when possible and split very long lines."""
    current = ""
    for line in text.splitlines():
        for start in range(0, len(line), size):
            part = line[start:start + size]
            if current and len(current) + len(part) >= size:
                yield current
                current = ""
            current = f"{current}\n{part}" if current else part
    if current:
        yield current


def table_chunks(markdown, size=1700):
    """Keep whole rows with the original headers across chunk boundaries."""
    header, separator, *rows = markdown.splitlines()
    prefix = f"{header}\n{separator}"
    current = prefix
    for row in rows:
        if len(prefix) + 1 + len(row) > size:
            continue
        if len(current) + 1 + len(row) > size:
            yield current
            current = prefix
        current += "\n" + row
    if current != prefix:
        yield current


def preview_page(page, max_side=1200, clip=None):
    import pymupdf

    area = clip if clip is not None else page.rect
    side = max(area.width, area.height)
    if not math.isfinite(side) or not 0 < side <= 14400:
        raise DocumentError("complex")
    if any(image[2] * image[3] > 16_000_000 for image in page.get_images(full=True)):
        raise DocumentError("complex")
    scale = min(1.5, max_side / side)
    return page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=clip, alpha=False).tobytes("png")


def illustration_area(page):
    """Crop a single prominent raster illustration. Ambiguous and vector pages stay intact."""
    boxes = [image["bbox"] for image in page.get_image_info()
             if image["width"] >= 200 and image["height"] >= 120]
    if len(boxes) != 1:
        return None
    import pymupdf

    area = pymupdf.Rect(boxes[0]) & page.rect
    if not page.rotation and 0.12 <= area.get_area() / page.rect.get_area() <= 0.85:
        return area


def extract(folder):
    import pymupdf
    from ingestion.extraction import extract_rows, markdown_table

    info = config.load_json(folder / "document.json")
    origin = {field: info[field] for field in ("document_id", "document_sha256")}
    texts, tables, figures = [], [], []
    without_text = 0
    truncated = False
    illustrated = 0
    with pymupdf.open(folder / "original.pdf") as pdf:
        if pdf.needs_pass:
            raise DocumentError("encrypted")
        if not 1 <= len(pdf) <= MAX_PAGES:
            raise DocumentError("pages")
        title = (pdf.metadata.get("title") or "").strip()[:180]
        for number, page in enumerate(pdf, 1):
            metadata = {**origin, "page": number}
            text = page.get_text("text", sort=True).strip()
            if len(text) > 2 * len(" ".join(text.split())):
                # Wide layouts can pad columns with spaces and interleave their lines.
                # Preserve each native text block before applying the page budget.
                text = "\n\n".join(block[4].strip() for block in page.get_text("blocks", sort=True)
                                   if block[6] == 0 and block[4].strip())
            without_text += not bool(text)
            truncated |= len(text) > 8500
            for index, chunk in enumerate(chunks(text[:8500]), 1):
                texts.append({**metadata, "element_id": f"page_{number:02d}_text_{index:02d}",
                              "modality": "text", "text": chunk})
            paths = page.get_drawings()
            if len(paths) <= 2500 and text and len(tables) < 50:
                for index, table in enumerate(page.find_tables(paths=paths).tables[:4], 1):
                    rows = extract_rows(page, table)
                    if len(rows) >= 2:
                        for offset, chunk in enumerate(table_chunks(markdown_table(rows[:30])), 1):
                            if len(tables) < 50:
                                tables.append({**metadata, "element_id": f"p{number:02d}_table_{index:02d}_{offset:02d}",
                                               "modality": "table", "text": chunk})
            # Store a bounded page preview to cover both embedded images and vector drawings.
            images = page.get_images(full=True)
            is_illustrated = any(image[2] >= 100 and image[3] >= 80 for image in images) or len(paths) >= 6
            illustrated += bool(is_illustrated)
            if (is_illustrated and len(figures) < MAX_FIGURES and len(paths) <= 2500
                    and all(image[2] * image[3] <= 16_000_000 for image in images)):
                relative = f"visuals/p{number:02d}.png"
                clip = illustration_area(page)
                data = preview_page(page, clip=clip)
                (folder / relative).write_bytes(data)
                figures.append({
                    **metadata, "element_id": f"p{number:02d}_visual", "modality": "schema",
                    "figure_id": f"Figure · p. {number}" if clip else f"Page {number}",
                    "image_path": f"{folder.name}/{relative}",
                    "image_sha256": hashlib.sha256(data).hexdigest(),
                })
        info.update(title=title, pages=len(pdf), without_text=without_text, figures=len(figures),
                    truncated=truncated or len(texts) + len(tables) > MAX_CHUNKS)
    if not texts:
        raise DocumentError("scanned")
    # Keep the first chunk of every searchable page before adding later chunks.
    texts.sort(key=lambda item: (item["element_id"].rsplit("_", 1)[1], item["page"]))
    texts = texts[:MAX_CHUNKS - len(tables)] + tables
    info["coverage"] = {
        "indexed_pages": len({record["page"] for record in texts}),
        "text_chunks": len(texts) - len(tables), "table_chunks": len(tables),
        "indexed_visual_pages": len(figures), "visual_candidate_pages": illustrated,
    }
    config.save_json(folder / "texts.json", texts)
    config.save_json(folder / "images.json", figures)
    config.save_json(folder / "document.json", info)


def child(folder, action, payload=None, *, timeout=STEP_TIMEOUT):
    """Run one resource-heavy operation at a time and release the model when it exits."""
    path = folder / f"result-{uuid4().hex}.json"
    try:
        result = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", "-m", "app.documents", action, str(folder), str(path)],
            input=json.dumps(payload), encoding="utf-8", cwd=config.ROOT, timeout=timeout,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        if result.returncode or not path.is_file():
            raise DocumentError("index")
        data = config.load_json(path)
        if "error" in data:
            raise DocumentError(data["error"])
        return data
    except subprocess.TimeoutExpired as error:
        raise DocumentError("timeout") from error
    finally:
        path.unlink(missing_ok=True)


def query(folder, action, text):
    from qdrant_client import QdrantClient
    from app.retrieval import query_hits

    info = config.load_json(folder / "document.json")
    if action == "images":
        if not info["figures"]:
            return []
        from sentence_transformers import SentenceTransformer
        vector = SentenceTransformer(config.IMAGE_MODEL, device="cpu").encode(
            [text], normalize_embeddings=True,
        )[0].tolist()
        model, size, count = config.IMAGE_MODEL, 512, 3
    else:
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding
        vector = HuggingFaceEmbedding(model_name=config.TEXT_MODEL, device="cpu").get_query_embedding(text)
        model, size, count = config.TEXT_MODEL, 1024, 8
    with closing(QdrantClient(path=str(folder / "qdrant"))) as client:
        return query_hits(client, {**info, "collection_name": action,
                                  "embedding_model": model, "vector_dimensions": size}, vector, count)


def index(folder, action):
    from ingestion.indexing import image_vectors, text_vectors, write_collection

    modality = action.removeprefix("index_")
    records = config.load_json(folder / (modality + ".json"))
    if not records:
        return
    if modality == "texts":
        model, size, vectors = config.TEXT_MODEL, 1024, text_vectors(records)
    else:
        model, size, vectors = config.IMAGE_MODEL, 512, image_vectors(records, folder.parent)
    write_collection(folder / "qdrant", modality, size, model, records, vectors)


class UploadedDocument:
    def __init__(self, folder, owner):
        self.folder = folder
        self.info = config.load_json(folder / "document.json")
        if self.info["owner"] != owner or self.info["document_id"] != folder.name:
            raise PermissionError("Invalid document owner.")
        self.cache = {}
        self._texts = None
        self._outline = None

    def text_records(self):
        if self._texts is None:
            self._texts = [item for item in config.load_json(self.folder / "texts.json")
                           if item["document_id"] == self.info["document_id"]
                           and item["document_sha256"] == self.info["document_sha256"]]
        return self._texts

    def outline(self):
        if self._outline is None:
            import pymupdf

            with pymupdf.open(self.folder / "original.pdf") as pdf:
                self._outline = [(normalize(title.strip()), page) for _, title, page in pdf.get_toc()
                                 if 1 <= page <= len(pdf)]
        return self._outline

    def public(self):
        result = {key: self.info[key] for key in (
            "document_id", "document_sha256", "name", "size", "pages", "without_text", "truncated",
        )}
        if "coverage" in self.info:
            result["coverage"] = self.info["coverage"]
        return result

    def source(self, modality, question, visual_hint):
        from app.config import source_id

        requested_pages = explicit_pages(question)
        if requested_pages and all(1 <= page <= self.info["pages"] for page in requested_pages):
            combined = "text_hits" if modality == "text" else "image_hits"
            return {combined: [hit for page in requested_pages
                               for hit in self.source_on_page(page, modality, question, visual_hint)[combined]]}
        codes = led_codes(question) if modality == "text" else set()
        if codes:
            matches = [
                {**record, "source_id": source_id(record), "text": "\n".join((header, row))}
                for record in self.text_records()
                if record["modality"] == "table"
                for code, header, row in led_rows(record["text"]) if code in codes
            ]
            if matches and {code for hit in matches for code, _, _ in led_rows(hit["text"])} == codes:
                # Keep the full table as evidence so quotations remain contiguous.
                ids = {hit["source_id"] for hit in matches}
                return {"text_hits": [{**r, "source_id": source_id(r)} for r in self.text_records() if source_id(r) in ids]}
        if modality == "text" and re.search(r"\b(?:vis|screws?)\b", normalize(question)):
            watts = {int(value) for value in re.findall(r"\b(\d+)\s*w\b", normalize(question))}
            if len(watts) >= 2:
                matches = [r for r in self.text_records() if watts <= {w for w, _ in screw_counts(r["text"])}]
                if matches:
                    return {"text_hits": [{**r, "source_id": source_id(r)} for r in matches[:4]]}
        if modality == "text" and SUMMARY.search(normalize(question)):
            records = self.text_records()
            pages = sorted({item["page"] for item in records if item["modality"] == "text"})
            selected = self.summary_pages(pages)
            # Allocate each page a share, keeping native text and any extracted table distinct.
            hits = []
            for page in sorted(selected):
                remaining = 2900 // len(selected)
                for record in (item for item in records if item["page"] == page):
                    lines = []
                    for line in record["text"].splitlines():
                        if len(line) + 1 > remaining:
                            break
                        lines.append(line)
                        remaining -= len(line) + 1
                    while lines and (lines[-1].strip().endswith(":") or re.fullmatch(r"\s*[\w]+\.\s*", lines[-1])):
                        if len(lines[-1].split()) <= 7:
                            lines.pop()
                        else:
                            break
                    if lines:
                        hits.append({**record, "source_id": source_id(record), "text": "\n".join(lines)})
            full = (len(hits) == len(records) and sum(len(hit["text"]) for hit in hits)
                    == sum(len(record["text"]) for record in records) and not self.info["without_text"]
                    and not self.info["truncated"])
            return {"text_hits": hits, "summary_complete": full}
        key = modality, question, visual_hint
        if key not in self.cache:
            action = "texts" if modality == "text" else "images"
            query_text = (visual_hint or question) if action == "images" else f"{question} {visual_hint}".strip()
            from app.answers import GenerationError

            try:
                hits = child(self.folder, action, query_text, timeout=240)
            except DocumentError as error:
                raise GenerationError("timeout" if error.code == "timeout" else "retrieval") from None
            if len(self.cache) == 12:
                self.cache.pop(next(iter(self.cache)))
            self.cache[key] = hits
        hits = self.cache[key]
        if modality == "text" and re.search(
            r"\b(?:procedur\w*|etapes|avant|apres|remplac\w*|install\w*|steps|before|after|replac\w*)\b", normalize(question)
        ):
            hits = self.expand_references(hits, question)
        return {"text_hits" if modality == "text" else "image_hits": hits}

    def expand_references(self, hits, question):
        from app.config import source_id

        top = hits[:4]
        headings = {heading for hit in top for heading in reference_headings(hit["text"])}
        if headings and re.search(r"\b(securite|precaution\w*|safety)\b", normalize(question)):
            headings.update(title for title, _ in self.outline()
                            if re.search(r"^(?:safety instructions|consignes de securite)$", title))
        candidates = []
        for heading in sorted(headings)[:4]:
            preferred = {page for title, page in self.outline() if title == heading}
            for record in sorted(self.text_records(), key=lambda item: item["page"] not in preferred):
                lines = record["text"].splitlines()
                if any(normalize(line.strip()) == heading and index + 1 < len(lines)
                       and len(lines[index + 1].strip()) > 40 for index, line in enumerate(lines)):
                    ref = source_id(record)
                    if ref not in {hit["source_id"] for hit in [*top, *candidates]}:
                        candidates.append({**record, "source_id": ref, "cross_reference": True})
                        related = [item for item in self.text_records()
                                   if item["page"] == record["page"] and item["modality"] == "text"
                                   and item["element_id"] > record["element_id"]]
                        for item in related[:1]:
                            candidates.append({**item, "source_id": source_id(item), "cross_reference": True})
                        break
        continuation = []
        present = {item["page"] for item in top}
        for anchor in top[:2]:
            page = anchor["page"] + 1
            if page in present or any(hit["page"] == page for hit in continuation):
                continue
            headings_on_page = {title for title, position in self.outline() if position == page}
            for record in self.text_records():
                if record["page"] != page or record["modality"] != "text":
                    continue
                if not re.match(r"^\s*[2-9]\.\s+", record["text"]):
                    break
                lines = []
                for line in record["text"].splitlines():
                    if normalize(line.strip()) in headings_on_page:
                        break
                    lines.append(line)
                if lines:
                    continuation.append({**record, "source_id": source_id(record),
                                         "text": "\n".join(lines)[:900], "cross_reference": True})
                break
        return [*top[:2], *candidates, *continuation, *hits[2:]]

    def summary_pages(self, pages):
        if len(pages) <= 4:
            return set(pages)
        patterns = (
            r"^(?:technical specifications|specifications|caracteristiques techniques|product overview|technology and components)$",
            r"^(?:disassembly and reassembly|maintenance procedures|demontage et remontage|entretien)$",
            r"^(?:diagnostics|troubleshooting|depannage)$",
            r"^(?:safety instructions|precautions de securite|before working inside your computer)$",
        )
        selected = set()
        for pattern in patterns:
            mapped = next((page for title, page in self.outline() if re.search(pattern, title)
                           and page in pages and page not in selected), None)
            if mapped:
                selected.add(mapped)
                continue
            for record in self.text_records():
                if record["page"] < 4 or record["page"] in selected or record["modality"] != "text":
                    continue
                lines = record["text"].splitlines()
                if any(re.search(pattern, normalize(line.strip())) and index + 1 < len(lines)
                       and len(lines[index + 1].strip()) > 45 for index, line in enumerate(lines)):
                    selected.add(record["page"])
                    break
        for i in range(4):
            if len(selected) < 4:
                body = [page for page in pages if page >= 4] or pages
                selected.add(body[round(i * (len(body) - 1) / 3)])
        return selected

    def citation(self, reference):
        from app.config import source_id

        for filename in ("texts.json", "images.json"):
            for item in config.load_json(self.folder / filename):
                if item["document_id"] != self.info["document_id"] or source_id(item) != reference:
                    continue
                result = {"page": item["page"], "document_name": self.info["name"], "source_id": reference}
                if filename == "images.json":
                    image = self.image_path(item).read_bytes()
                    if hashlib.sha256(image).hexdigest() != item["image_sha256"]:
                        raise ValueError("The document image changed after indexing.")
                    return {**result, "image": image, "media_type": "image/png"}
                return {**result, "text": item["text"]}
        raise ValueError("Unknown document source.")

    def source_on_page(self, page, modality, question, visual_hint):
        from app.config import source_id

        name = "texts" if modality == "text" else "images"
        field = "text_hits" if modality == "text" else "image_hits"
        path = self.folder / f"{name}.json"
        records = config.load_json(path)
        matches = [item for item in records if item["page"] == page and item["document_id"] == self.info["document_id"]]
        if modality == "images" and not matches and 1 <= page <= self.info["pages"]:
            if sum(item.get("on_demand", False) for item in records) < 6:
                if item := self.extra_visual(page):
                    config.save_json(path, [*records, item])
                    matches = [item]
        return {field: [{**item, "source_id": source_id(item)} for item in matches]}

    def extra_visual(self, number):
        import pymupdf

        with pymupdf.open(self.folder / "original.pdf") as pdf:
            page = pdf[number - 1]
            if not page.get_images() and len(page.get_drawings()) < 6:
                return None
            try:
                data = preview_page(page, clip=illustration_area(page))
            except DocumentError:
                return None
        relative = f"visuals/p{number:02d}.png"
        (self.folder / relative).write_bytes(data)
        return {"document_id": self.info["document_id"], "document_sha256": self.info["document_sha256"],
                "page": number, "element_id": f"p{number:02d}_visual", "modality": "schema",
                "figure_id": f"Page {number}", "image_path": f"{self.folder.name}/{relative}",
                "image_sha256": hashlib.sha256(data).hexdigest(), "on_demand": True}

    def image_path(self, image):
        path = (self.folder.parent / image["image_path"]).resolve()
        if not path.is_relative_to(self.folder / "visuals") or image["document_id"] != self.info["document_id"]:
            raise ValueError("Invalid document image.")
        return path

    def page(self, number):
        import pymupdf

        with pymupdf.open(self.folder / "original.pdf") as pdf:
            return preview_page(pdf[number - 1])


def worker():
    import pymupdf

    action, directory, output = sys.argv[1:]
    folder = Path(directory)
    try:
        result = {}
        if action == "extract":
            extract(folder)
        elif action.startswith("index_"):
            index(folder, action)
        else:
            result = query(folder, action, json.load(sys.stdin))
    except DocumentError as error:
        result = {"error": error.code}
    except (pymupdf.FileDataError, pymupdf.EmptyFileError):
        result = {"error": "invalid"}
    config.save_json(Path(output), result)


if __name__ == "__main__":
    worker()
