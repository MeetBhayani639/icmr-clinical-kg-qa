import hashlib
import json
from pathlib import Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def register_documents(raw_dir: Path, registry_dir: Path) -> list[dict]:
    registry_dir.mkdir(parents=True, exist_ok=True)
    registry_path = registry_dir / "documents.json"
    existing = json.loads(registry_path.read_text(encoding="utf-8")) if registry_path.exists() else []
    by_filename = {item.get("filename"): item for item in existing if item.get("filename")}
    registry = []
    for path in sorted(raw_dir.glob("*.pdf")):
        digest = _sha256(path)
        document = dict(by_filename.get(path.name, {}))
        document.setdefault("document_id", path.stem)
        document.setdefault("title", f"ICMR Standard Treatment Workflow - {path.stem}")
        document.setdefault(
            "publisher",
            "Indian Council of Medical Research / Department of Health Research",
        )
        document.setdefault("specialty", "Multiple clinical specialties")
        document.setdefault("source_url", None)
        document.setdefault("publication_year", None)
        document.setdefault("version", None)
        document["filename"] = path.name
        document["local_path"] = str(path)
        document["sha256"] = digest
        document["checksum"] = digest
        document.setdefault("page_count", None)
        document.setdefault("status", "registered")
        document.setdefault("processing_status", "registered")
        document.setdefault("authority", "Official ICMR clinical guideline")
        registry.append(document)
    registry_path.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")
    return registry
