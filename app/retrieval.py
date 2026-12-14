"""Recherche dans Qdrant, classement multilingue et fusion des pages."""

import json
import re
import subprocess
import unicodedata
from contextlib import closing
from pathlib import Path
from time import perf_counter

from app.config import COLLECTIONS, DATA, DOC_ID, EXTRACTION, IMAGE_MODEL, MANUAL, QDRANT, TEXT_MODEL
from app.config import diagram_file, fingerprint, load_json, source_id


CODE = re.compile(r"(?<!\w)AL[ \t]*[-‐‑–]?[ \t]*(\d{2})(?!\w)", re.IGNORECASE)

# Le même concept peut apparaître dans trois langues.
CONCEPT_TERMS = {
    "controllers": ("controleur", "controller", "وحدة التحكم", "وحدتا التحكم", "المتحكم"),
    "dual": ("deux", "two", "both", "اثنان", "مسارين", "وحدتا"),
    "fc": ("fibre channel", "fiber channel", "fc", "القناة الليفية", "فايبر شانل"),
    "independent": ("independant", "independent", "redondant", "redundant", "مستقل"),
    "paths": ("chemin", "path", "multipath", "mpio", "مسار"),
    "zoning": ("zoning",),
    "masking": ("lun masking", "masquage lun"),
    "multipath": ("mpio", "multipath", "chemins multiples"),
    "indicator": ("voyant", "indicator", "led", "ضوء", "مؤشر"),
    "orange": ("orange", "برتقالي"),
    "red": ("rouge", "red", "أحمر"),
    "green": ("vert", "green", "أخضر"),
    "capacity": ("capacite", "capacity", "سعة"),
    "alarm": ("alarme", "alarm", "إنذار"),
    "raid": ("raid",),
    "unspecified": ("non specifie", "n est prescrit", "not specified", "غير محدد"),
    "approval": ("approbation", "validation", "approval", "موافقة"),
    "ticket": ("ticket", "تذكرة"),
    "workflow": ("workflow", "circuit", "سير العمل", "مسار العمل"),
}
STOP_WORDS = set(
    "le la les un une des que quel quelle quels dans sur pour du au et est "
    "the a an of on in for does what which is are show shows how de san lab 2000".split()
)
COLOR_NAMES = {"orange": "Orange", "red": "Rouge", "green": "Vert"}


def normalize(text):
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def concepts(text):
    normalized = normalize(text)
    found = set()
    for concept, terms in CONCEPT_TERMS.items():
        for term in terms:
            term = normalize(term)
            if term in normalized and (
                len(term) > 3 or re.search(rf"\b{re.escape(term)}\b", normalized)
            ):
                found.add(concept)
                break
    return found


def codes(text):
    return {"AL-" + match.group(1) for match in CODE.finditer(text)}


IDENTIFIER = re.compile(r"(?<!\w)([a-z]{2,}(?:-[a-z]+)*)[ \t]*[-‐‑–][ \t]*(\d{2,})(?!\w)", re.I)
SHORT_IDENTIFIER = re.compile(r"(?<!\w)(al|fig)[ \t]*(\d{2,})(?!\w)", re.I)


def identifiers(text):
    return {f"{prefix.upper()}-{digits}" for prefix, digits in IDENTIFIER.findall(text) + SHORT_IDENTIFIER.findall(text)
            if prefix.lower() not in {"page", "section", "lab", "san-lab"}}


def alarm_rows(text):
    """Normalize the lookup key only. Keep the original row as a citable span."""
    rows = []
    for raw in text.splitlines():
        line = raw.strip()
        if "|" in line:
            columns = [cell.strip() for cell in line.strip("|").split("|")]
        else:
            match = CODE.match(line)
            if not match:
                continue
            columns = [match[0], *re.split(r"\s{2,}|\t+", line[match.end():].strip(), maxsplit=2)]
        if len(columns) != 4 or not CODE.fullmatch(columns[0]) or not columns[2].strip("- "):
            continue
        color = columns[1].capitalize()
        if color in COLOR_NAMES.values():
            rows.append({"code": next(iter(codes(columns[0]))), "color": color,
                         "meaning": columns[2], "reference": columns[3], "quote": line})
    return rows


def table_codes(text):
    return {row["code"] for row in alarm_rows(text)}


def cases():
    """Charger les scénarios réservés aux exemples du web, à la relecture et aux mesures."""
    baseline = load_json(DATA / "evaluation_cases.json")
    if baseline["document_sha256"] != fingerprint(MANUAL):
        raise ValueError("The baseline evaluation belongs to a different manual.")
    examples = baseline["cases"]
    examples[2]["visual_query"] = "two independent Fibre Channel paths multipathing network switches"
    examples.extend([
        {
            "id": "Q6", "question": "Que signifie le code d’alarme AL-04 sur le SAN-LAB 2000 ?",
            "expected_pages": [5], "expected_text_ids": ["page_05_text", "p05_table_01"],
            "expected_figure_ids": [], "expected_answer": "AL-04 means low free capacity.",
        },
        {
            "id": "Q7", "question": "أي رسم يوضح مسارين مستقلين للقناة الليفية؟",
            "visual_query": "two independent Fibre Channel paths multipathing network switches",
            "expected_pages": [3], "expected_text_ids": ["page_03_text", "p03_table_01"],
            "expected_figure_ids": ["FIG-02"], "expected_answer": "FIG-02, page 3.",
        },
        {
            "id": "Q8", "question": "هل يلزم الحصول على موافقة قبل إنشاء تذكرة؟",
            "expected_pages": [6], "expected_text_ids": ["page_06_text", "p06_table_01"],
            "expected_figure_ids": [], "expected_answer": "Explicit human approval is required.",
        },
        {
            "id": "Q9", "question": "Quel schéma présente le workflow de traitement d'une alerte ?",
            "visual_query": "workflow flowchart for handling a maintenance alert and approving a ticket",
            "expected_pages": [6], "expected_text_ids": ["page_06_text"],
            "expected_figure_ids": ["FIG-05"], "expected_answer": "FIG-05, page 6.",
        },
    ])
    return examples


def manifest(modality):
    """Vérifier le PDF et le modèle avant de lancer une recherche par modalité."""
    collection, model, size, filename = COLLECTIONS[modality]
    data = load_json(QDRANT / filename)
    expected = {
        "document_id": DOC_ID, "document_sha256": fingerprint(MANUAL), "collection_name": collection,
        "embedding_model": model, "vector_dimensions": size,
    }
    if any(data.get(key) != value for key, value in expected.items()):
        raise ValueError(f"{filename} does not match the current manual and model.")
    return data


def query_hits(client, config, vector, limit):
    """Filtrer les points par document, version et modèle avant le calcul du classement."""
    from qdrant_client.models import FieldCondition, Filter, MatchValue

    collection = config["collection_name"]
    if len(vector) != config["vector_dimensions"]:
        raise ValueError(f"{collection}: query vector dimensions differ from the manifest.")
    fields = ("document_sha256", "embedding_model", "document_id")
    document_filter = Filter(must=[
        FieldCondition(key=field, match=MatchValue(value=config[field])) for field in fields
    ])
    points = client.query_points(
        collection_name=collection, query=vector, limit=limit,
        query_filter=document_filter, with_payload=True,
    ).points
    hits = []
    for point in points:
        record = dict(point.payload)
        for field in fields:
            if record.get(field) != config[field]:
                raise ValueError(f"{collection}: invalid point {point.id} ({field}).")
        hits.append({**record, "source_id": source_id(record), "score": float(point.score)})
    return hits


def run_ocr(records):
    """Vérifier les fichiers des figures et indexer le texte OCR par identifiant de schéma."""
    paths = []
    for record in records:
        path = diagram_file(record["image_path"])
        if fingerprint(path) != record["image_sha256"]:
            raise ValueError(f"Diagram changed since indexing: {path.name}")
        paths.append(path)
    # Les chemins passent par l’entrée standard et restent séparés du code PowerShell.
    command = (
        "[Console]::InputEncoding = New-Object System.Text.UTF8Encoding($false); "
        "$paths = [Console]::In.ReadToEnd() | ConvertFrom-Json; "
        "& ./ocr.ps1 -ImagePaths $paths"
    )
    completed = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
        cwd=Path(__file__).resolve().parent, input=json.dumps([str(path) for path in paths]),
        encoding="utf-8", capture_output=True, timeout=120,
    )
    if completed.returncode:
        raise RuntimeError(completed.stderr.strip())
    recognized = {row["name"]: row["text"].strip() for row in json.loads(completed.stdout)}
    if set(recognized) != {path.name for path in paths} or not all(recognized.values()):
        raise ValueError("OCR did not return text for every indexed diagram.")
    return {
        record["figure_id"]: recognized[path.name]
        for record, path in zip(records, paths, strict=True)
    }


def text_matcher(question):
    """Build a scorer for exact alarm rows, concepts and shared words."""
    query_codes = codes(question)
    query_concepts = concepts(question)
    tokens = set(re.findall(r"\w+", normalize(question))) - STOP_WORDS

    def matches(text):
        words = set(re.findall(r"\w+", normalize(text)))
        return (
            len(query_codes & table_codes(text)),
            len(query_concepts & concepts(text)),
            len(tokens & words),
        )

    return matches


def rank_text(question, hits):
    """Favor real alarm rows, then use semantic rank plus multilingual term overlap."""
    matches = text_matcher(question)
    keys = identifiers(question)

    def score(ranked_hit):
        rank, hit = ranked_hit
        alarm_matches, concept_matches, word_matches = matches(hit["text"])
        exact = len(keys & identifiers(hit["text"]))
        return alarm_matches, exact, 1 / rank + 0.25 * concept_matches + 0.04 * word_matches

    return [hit for _, hit in sorted(enumerate(hits, 1), key=score, reverse=True)]


def rank_images(case, hits, ocr):
    query_concepts = concepts(case["question"] + " " + case["visual_query"])
    requested = identifiers(case["question"])

    def score(ranked_hit):
        rank, hit = ranked_hit
        score = 1 / rank + 0.35 * len(query_concepts & concepts(ocr[hit["figure_id"]]))
        return hit["figure_id"] in requested, score

    return [hit for _, hit in sorted(enumerate(hits, 1), key=score, reverse=True)]


def exact_hits(client, config, question, dense):
    """Supplement dense hits with version-checked records for exact identifiers."""
    keys = identifiers(question)
    if not keys:
        return dense
    records = load_json(EXTRACTION / "tables.json") + load_json(EXTRACTION / "texts.json")
    known = {hit["element_id"] for hit in dense}
    wanted = [item for item in records if item["element_id"] not in known
              and keys & identifiers(item["text"])]
    return dense + indexed_records(client, config, wanted)


def indexed_records(client, config, wanted):
    from uuid import NAMESPACE_URL, uuid5

    if not wanted:
        return []
    ids = [str(uuid5(NAMESPACE_URL, f"{DOC_ID}:{item['element_id']}")) for item in wanted]
    points = client.retrieve(config["collection_name"], ids, with_payload=True)
    extra = []
    for point in points:
        item = point.payload
        if all(item.get(key) == config[key] for key in ("document_id", "document_sha256", "embedding_model")):
            extra.append({**item, "source_id": source_id(item), "score": None})
    return extra


def alarm_meaning_lookup(question):
    """Match a direct request for the meaning of a single alarm identifier."""
    q = normalize(question).strip().rstrip(" ?!.")
    prefix = r"(?:que signifie|que veut dire|what (?:does|is)|(?:code|alarme|alarm))"
    return bool(CODE.fullmatch(q) or re.fullmatch(
        rf"{prefix}\s+(?:(?:le code|le code d['’]alarme|l['’]alarme|the (?:code|alarm))\s+)?"
        rf"{CODE.pattern}(?:\s+mean)?", q, re.I))


def lookup_code(question):
    """Follow the row's documentary references when a procedure is requested."""
    from qdrant_client import QdrantClient

    settings = manifest("text")
    requested = codes(question)
    with closing(QdrantClient(path=str(QDRANT))) as client:
        hits = exact_hits(client, settings, question, [])
        matches = [hit for hit in hits if requested & table_codes(hit["text"])]
        if alarm_meaning_lookup(question):
            return matches
        references = {ref for hit in matches for row in alarm_rows(hit["text"])
                      if row["code"] in requested for ref in identifiers(row["reference"])
                      if not ref.startswith("FIG-")}
        if not references:
            return []
        linked = exact_hits(client, settings, " ".join(sorted(references)), [])
        pages = [hit for hit in linked if hit["modality"] == "text"
                 and hit["page"] not in {row["page"] for row in matches}
                 and not re.search(r"\bReference\s+Type\s+Contenu\b", hit["text"], re.I)]
        return matches + pages[:2] if pages else []


def lookup_figure(modality, question):
    """Read a unique referenced figure and its actual page caption from the current index."""
    from qdrant_client import QdrantClient

    figures = {ref for ref in identifiers(question) if ref.startswith("FIG-")}
    alarms = codes(question)
    if not figures and len(alarms) == 1:
        for hit in lookup_code(next(iter(alarms))):
            for row in alarm_rows(hit["text"]):
                if row["code"] in alarms:
                    figures.update(ref for ref in identifiers(row["reference"]) if ref.startswith("FIG-"))
    if len(figures) != 1:
        return None
    figure = next(iter(figures))
    images = [record for record in load_json(EXTRACTION / "images.json") if record["figure_id"] == figure]
    if len(images) != 1:
        return None
    page = images[0]["page"]
    pattern = re.compile(rf"^\s*{re.escape(figure)}\s*:", re.I)
    native = next((record for record in load_json(EXTRACTION / "texts.json") if record["page"] == page), None)
    caption = next((line.strip() for line in native["text"].splitlines() if pattern.match(line)), "") if native else ""
    if not caption:
        return None
    with closing(QdrantClient(path=str(QDRANT))) as client:
        image_hits = indexed_records(client, manifest("images"), images)
        text_hits = indexed_records(client, manifest("text"), [native])
    if not image_hits or not text_hits or caption not in text_hits[0]["text"]:
        return None
    if modality == "text":
        return {"text_hits": text_hits}
    return {"image_hits": image_hits, "ocr": {figure: caption}}


def compute_text(examples):
    """Encoder les questions sur CPU et renvoyer les six résultats bruts et reclassés de chaque recherche."""
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    from qdrant_client import QdrantClient

    config = manifest("text")
    model = HuggingFaceEmbedding(model_name=TEXT_MODEL, device="cpu")
    results = {}
    with closing(QdrantClient(path=str(QDRANT))) as client:
        for case in examples:
            started = perf_counter()
            question = case["question"]
            raw = query_hits(client, config, model.get_query_embedding(question), 6)
            search_done = perf_counter()
            ranked = rank_text(question, exact_hits(client, config, question, raw))[:6]
            results[case["id"]] = {
                "raw": raw, "ranked": ranked,
                "search_seconds": round(search_done - started, 4),
                "rerank_seconds": round(perf_counter() - search_done, 4),
            }
            print(case["id"], [hit["element_id"] for hit in ranked], flush=True)
    return results


def compute_images(examples):
    """Combiner CLIP et OCR pour renvoyer les schémas classés et le texte lu sur les figures."""
    from qdrant_client import QdrantClient
    from sentence_transformers import SentenceTransformer

    config = manifest("images")
    records = [record for record in load_json(EXTRACTION / "images.json") if record["modality"] == "schema"]
    if any(item["document_sha256"] != config["document_sha256"] for item in records):
        raise ValueError("The diagram metadata belongs to a different manual.")
    ocr = run_ocr(records)
    model = SentenceTransformer(IMAGE_MODEL, device="cpu")
    results = {}
    with closing(QdrantClient(path=str(QDRANT))) as client:
        for case in examples:
            if "visual_query" not in case:
                continue
            started = perf_counter()
            vector = model.encode([case["visual_query"]], normalize_embeddings=True)[0].tolist()
            raw = query_hits(client, config, vector, config["vector_count"])
            search_done = perf_counter()
            ranked = rank_images(case, raw, ocr)
            results[case["id"]] = {
                "raw": raw, "ranked": ranked,
                "search_seconds": round(search_done - started, 4),
                "rerank_seconds": round(perf_counter() - search_done, 4),
            }
            print(case["id"], [hit["figure_id"] for hit in ranked], flush=True)
    return results, ocr


def fuse_pages(text_hits, image_hits):
    """Fusionner les rangs des deux listes en comptant chaque page une fois par modalité."""
    scores = {}
    for hits in (text_hits, image_hits):
        seen = set()
        for rank, hit in enumerate(hits, 1):
            page = hit["page"]
            if page not in seen:
                scores[page] = scores.get(page, 0) + 1 / (60 + rank)
                seen.add(page)
    return sorted(scores, key=lambda page: (-scores[page], page))[:4]


def build_evidence(text_hits, image_hits, ocr):
    """Fournir au graphe les pages retenues, leurs extraits citables et le premier schéma pertinent."""
    pages = fuse_pages(text_hits, image_hits)
    evidence = {}
    for page in pages:
        # Les tableaux gardent leur propre référence sur la même page.
        for hit in text_hits:
            if hit["page"] == page:
                evidence[hit["source_id"]] = hit["text"]
    image = next((hit for hit in image_hits if hit["page"] in pages), None)
    if image:
        evidence[image["source_id"]] = ocr[image["figure_id"]]
    return pages, evidence, image
