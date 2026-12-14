"""Chemins, paramètres du manuel et lecture des données de MaintiDoc."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MANUAL = DATA / "Manuel_Maintenance_SAN_Projet_Integrateur.pdf"
EXTRACTION = DATA / "maintidoc_san_extraction"
QDRANT = EXTRACTION / "indices" / "qdrant"
EVALUATION = EXTRACTION / "evaluation"
STATE = Path(os.environ.get("MAINTIDOC_STATE_DIR", EXTRACTION / "maintenance")).resolve()
DEMO_DATABASE = STATE / "demo.sqlite3"
DOC_ID = "SAN-MAN-001"
TEXT_MODEL = "BAAI/bge-m3"
IMAGE_MODEL = "sentence-transformers/clip-ViT-B-32"


MANUAL_EQUIPMENT = "SAN-LAB-2000"
EQUIPMENT_LABEL = "SAN-LAB 2000"
OTHER_EQUIPMENT = "SAN-LAB-3000"
FIGURES_BY_PAGE = {page: f"FIG-{page - 1:02d}" for page in range(2, 7)}

ANSWER_MODELS = {
    "groq": "qwen/qwen3.8-27b",
    "ollama": "qwen3-vl:2b-instruct",
    "qlora": "maintidoc-finetuned",
}
DEFAULT_PROVIDER = "groq"


def standard_provider(provider):
    """Keep the experimental text model out of vision and query rewriting."""
    return "ollama" if provider == "qlora" else provider

GROQ_BASE_URL = "https://api.groq.com"  # Le SDK ajoute le chemin de l’API.
OLLAMA_HOST = "http://127.0.0.1:11434"


# Même contrat pour la construction, la recherche et le benchmark.
COLLECTIONS = {
    "text": ("san_text", TEXT_MODEL, 1024, "manifest.json"),
    "images": ("san_images", IMAGE_MODEL, 512, "images_manifest.json"),
}


def source_id(record):
    return f"{record['document_id']}:p{record['page']}:{record['element_id']}"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def diagram_file(stored_path):
    """Resolve an indexed image inside the extracted-diagrams directory."""
    path = (DATA / str(stored_path).replace("\\", "/")).resolve()
    if not path.is_relative_to((EXTRACTION / "images").resolve()) or not path.is_file():
        raise ValueError("The indexed diagram is unavailable.")
    if path.stat().st_size > 4 * 1024 * 1024:
        raise ValueError("The diagram exceeds the 4 MiB input limit.")
    return path
