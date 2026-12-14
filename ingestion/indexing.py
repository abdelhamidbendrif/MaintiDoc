"""Stage 1. Build or inspect persistent text and image collections in Qdrant."""

import argparse
import subprocess
from datetime import datetime
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models

from app.config import COLLECTIONS, DOC_ID, EXTRACTION, IMAGE_MODEL, MANUAL, QDRANT, ROOT, TEXT_MODEL
from app.config import fingerprint, load_json, save_json


def inspect_index(index=QDRANT, manual=MANUAL):
    """Verify both saved collection manifests, settings and point counts."""
    document_hash = fingerprint(manual)
    manifests = [load_json(index / item[3]) for item in COLLECTIONS.values()]
    summary = {}
    with closing(QdrantClient(path=str(index))) as client:
        for (name, model, size, _), manifest in zip(COLLECTIONS.values(), manifests, strict=True):
            expected = (name, model, size, document_hash, DOC_ID)
            keys = ("collection_name", "embedding_model", "vector_dimensions", "document_sha256", "document_id")
            if tuple(manifest.get(key) for key in keys) != expected:
                raise ValueError(f"{name}: saved settings do not match this manual or model.")
            params = client.get_collection(name).config.params.vectors
            count = client.count(name, exact=True).count
            if params.size != size or params.distance != models.Distance.COSINE or count != manifest["vector_count"]:
                raise ValueError(f"{name}: Qdrant size {params.size}, points {count}, expected {size} and {manifest['vector_count']}.")
            summary[name] = {"points": count, "dimensions": size}
    return summary


def text_vectors(records):
    from llama_index.core.schema import MetadataMode, TextNode
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    model = HuggingFaceEmbedding(model_name=TEXT_MODEL, device="cpu", embed_batch_size=1)
    texts = []
    for record in records:
        metadata = {key: record[key] for key in ("document_id", "page", "element_id", "modality")}
        texts.append(TextNode(text=record["text"], metadata=metadata).get_content(MetadataMode.EMBED))
    return model.get_text_embedding_batch(texts, show_progress=True)


def image_vectors(records, data_dir):
    from PIL import Image
    from sentence_transformers import SentenceTransformer

    pictures = []
    try:
        for record in records:
            path = data_dir / record["image_path"]
            if fingerprint(path) != record["image_sha256"]:
                raise ValueError(f"Re-extract the manual before indexing {path.name}.")
            with Image.open(path) as picture:
                pictures.append(picture.convert("RGB"))
        model = SentenceTransformer(IMAGE_MODEL, device="cpu")
        return model.encode(pictures, normalize_embeddings=True, show_progress_bar=True).tolist()
    finally:
        for picture in pictures:
            picture.close()


def index_collection(modality, index, extracted, manual):
    """Populate one collection inside a temporary index directory."""
    name, model, size, manifest_name = COLLECTIONS[modality]
    document_hash = fingerprint(manual)
    if modality == "text":
        source = load_json(extracted / "texts.json") + load_json(extracted / "tables.json")
        records = [record for record in source if record["text"].strip()]
    else:
        source = load_json(extracted / "images.json")
        records = [record for record in source if record["modality"] == "schema"]
    if not records or {item.get("document_sha256") for item in records} != {document_hash}:
        raise ValueError("Run Stage 0 to extract the current manual before building Qdrant.")

    vectors = text_vectors(records) if modality == "text" else image_vectors(records, extracted.parent)
    write_collection(index, name, size, model, records, vectors)
    save_json(index / manifest_name, {
        "schema_version": 1, "storage_backend": "qdrant-local", "collection_name": name,
        "document_id": DOC_ID, "document_sha256": document_hash, "embedding_model": model,
        "vector_dimensions": size, "vector_count": len(records),
    })


def write_collection(index, name, size, model, records, vectors):
    """Store one collection in a versioned local Qdrant index."""
    points = [
        models.PointStruct(
            id=str(uuid5(NAMESPACE_URL, f"{record['document_id']}:{record['element_id']}")),
            vector=vector,
            payload={**record, "embedding_model": model},
        )
        for record, vector in zip(records, vectors, strict=True)
    ]
    with closing(QdrantClient(path=str(index))) as client:
        client.create_collection(name, vectors_config=models.VectorParams(size=size, distance=models.Distance.COSINE))
        client.upsert(name, points=points, wait=True)


def build_index(index=QDRANT, extracted=EXTRACTION, manual=MANUAL):
    """Reuse a valid index or build an unpublished index with one model per process."""
    if index.exists():
        return inspect_index(index, manual)
    index.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".building-", dir=index.parent) as directory:
        staged = Path(directory) / "qdrant"
        for modality in COLLECTIONS:
            subprocess.run(
                [sys.executable, "-B", "-X", "utf8", "-m", "ingestion.indexing",
                 modality, "--index", str(staged), "--extraction", str(extracted),
                 "--manual", str(manual)],
                check=True, cwd=ROOT,
            )
        summary = inspect_index(staged, manual)
        staged.rename(index)
    return summary


def verify_text(index, extracted):
    """Compare stored text with the freshly extracted PDF records."""
    records = load_json(extracted / "texts.json") + load_json(extracted / "tables.json")
    expected = {item["element_id"]: item["text"] for item in records if item["text"].strip()}
    with closing(QdrantClient(path=str(index))) as client:
        points, next_page = client.scroll(COLLECTIONS["text"][0], limit=len(expected) + 1, with_payload=True)
        actual = {point.payload["element_id"]: point.payload["text"] for point in points}
    if next_page or len(points) != len(expected) or actual != expected:
        raise ValueError("Qdrant content differs from extracted records.")


def rebuild_text():
    """Stage a full replacement. Preserve the image collection and all private state."""
    from ingestion.extraction import extract_manual
    from app.retrieval import alarm_rows

    inspect_index()
    with TemporaryDirectory(dir=EXTRACTION.parent) as directory:
        staged = Path(directory) / EXTRACTION.name
        extract_manual(output=staged)
        tables = load_json(staged / "tables.json")
        if not tables or not any(alarm_rows(table["text"]) for table in tables):
            raise ValueError("No readable alarm table. Review the extraction before publishing.")
        if load_json(staged / "images.json") != load_json(EXTRACTION / "images.json"):
            raise ValueError("Images changed. Build a new multimodal index.")
        target = staged / "indices" / "qdrant"
        target.mkdir(parents=True)
        name, _, size, filename = COLLECTIONS["images"]
        image_manifest = load_json(QDRANT / filename)
        with closing(QdrantClient(path=str(QDRANT))) as old_index:
            images, more = old_index.scroll(name, limit=image_manifest["vector_count"], with_vectors=True)
            if more or len(images) != image_manifest["vector_count"]:
                raise ValueError("Incomplete diagram index.")
        with closing(QdrantClient(path=str(target))) as client:
            client.create_collection(name, vectors_config=models.VectorParams(size=size, distance=models.Distance.COSINE))
            client.upsert(name, points=[models.PointStruct(id=p.id, vector=p.vector, payload=p.payload)
                                        for p in images], wait=True)
        save_json(target / filename, image_manifest)
        index_collection("text", target, staged, MANUAL)
        summary = inspect_index(target)
        verify_text(target, staged)
        backup = ROOT.parent / datetime.now().strftime("index-before-%Y%m%d-%H%M%S-%f")
        backup.mkdir()
        moved = []
        try:
            for name in ("tables", "tables.json", "texts.json", "page_texts", "indices/qdrant"):
                old = EXTRACTION / name
                saved = backup / old.name
                old.rename(saved)
                moved.append((old, saved, staged / name))
                (staged / name).rename(old)
            verify_text(QDRANT, EXTRACTION)
        except BaseException:
            for old, saved, replacement in reversed(moved):
                if old.exists():
                    old.rename(replacement)
                saved.rename(old)
            raise
        print("Previous data:", backup)
        return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inspect", "rebuild-text", "build", "text", "images"))
    parser.add_argument("--index", type=Path, default=QDRANT)
    parser.add_argument("--extraction", type=Path, default=EXTRACTION)
    parser.add_argument("--manual", type=Path, default=MANUAL)
    args = parser.parse_args()
    index, extraction, manual = args.index.resolve(), args.extraction.resolve(), args.manual.resolve()
    if args.action == "rebuild-text":
        print(rebuild_text())
    elif args.action == "build":
        print(build_index(index, extraction, manual))
    elif args.action == "inspect":
        print(inspect_index(index, manual))
    else:
        index_collection(args.action, index, extraction, manual)


if __name__ == "__main__":
    main()
