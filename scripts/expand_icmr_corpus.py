import argparse
from html.parser import HTMLParser
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from urllib.parse import quote, urljoin, urlparse
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ingestion.extract import extract_pdf


RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
REGISTRY_PATH = ROOT / "data" / "registry" / "documents.json"
STW_LISTING = "https://www.icmr.gov.in/standard-treatment-workflows-stws"
GUIDELINE_LISTING = "https://www.icmr.gov.in/guidelines"
PUBLISHER = "Indian Council of Medical Research / Department of Health Research"

CLINICAL_GUIDELINE = re.compile(
    r"\b(?:cancer|carcinoma|lymphoma|leukemia|leukaemia|tumou?r|neoplasm|"
    r"diabetes|celiac|ricketts|retinoblastoma|antimicrobial|treatment guidelines|"
    r"diagnosis and management|management of|diagnosis of|essential diagnostics|"
    r"hematopoietic cell transplantation|do not attempt resuscitation|"
    r"hospital infection control|candida auris)\b",
    re.IGNORECASE,
)
EXCLUDED_GUIDELINE = re.compile(
    r"\b(?:annual report|research|workshop|ethical|ethics|standard operating "
    r"procedures|laborator(?:y|ies)|monograph|policy|protocol|advisory for research)\b",
    re.IGNORECASE,
)
CLINICAL_GUIDELINE_SECTIONS = {
    "cancer",
    "index tb guidelines",
    "evidence based status of sct",
}


class ICMRListingParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.records = []
        self.section = ""
        self.row = None
        self.cell = None
        self.in_section_heading = False
        self.heading_parts = []
        self.in_card_header = False
        self.in_card_link = False
        self.card_parts = []

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        classes = attributes.get("class", "").split()
        if tag in {"h2", "h3", "h4"}:
            self.in_section_heading = True
            self.heading_parts = []
        elif tag == "div" and "card-header" in classes:
            self.in_card_header = True
        elif tag == "a" and self.in_card_header:
            self.in_card_link = True
            self.card_parts = []
        elif tag == "tr":
            self.row = {"cells": [], "section": self.section}
        elif tag in {"td", "th"} and self.row is not None:
            self.cell = {"text": [], "links": []}
            self.row["cells"].append(self.cell)
        elif tag == "a" and self.row is not None and self.cell is not None:
            href = attributes.get("href", "")
            if href:
                self.cell["links"].append(href)

    def handle_endtag(self, tag):
        if tag in {"h2", "h3", "h4"} and self.in_section_heading:
            heading = " ".join(self.heading_parts).strip()
            if heading:
                self.section = heading
            self.in_section_heading = False
        elif tag == "a" and self.in_card_link:
            heading = " ".join(self.card_parts).strip()
            if heading:
                self.section = heading
            self.in_card_link = False
        elif tag == "div" and self.in_card_header:
            self.in_card_header = False
        elif tag in {"td", "th"}:
            self.cell = None
        elif tag == "tr" and self.row is not None:
            cells = self.row["cells"]
            if len(cells) >= 3:
                title = " ".join(cells[1]["text"]).strip()
                urls = cells[2]["links"]
                pdf_url = next((url for url in urls if ".pdf" in url.casefold()), None)
                if title and pdf_url:
                    self.records.append({
                        "title": re.sub(r"\s+", " ", title).strip(),
                        "specialty": self.row["section"],
                        "url": pdf_url,
                    })
            self.row = None
            self.cell = None

    def handle_data(self, data):
        if self.in_section_heading:
            self.heading_parts.append(data)
        if self.in_card_link:
            self.card_parts.append(data)
        if self.cell is not None:
            self.cell["text"].append(data)


def parse_listing(html: str, listing_url: str) -> list[dict]:
    parser = ICMRListingParser()
    parser.feed(html)
    records = []
    seen_urls = set()
    for record in parser.records:
        url = quote(urljoin(listing_url, record["url"]), safe=":/?&=%#")
        if urlparse(url).hostname not in {"icmr.gov.in", "www.icmr.gov.in"}:
            continue
        if not urlparse(url).path.casefold().endswith(".pdf") or url in seen_urls:
            continue
        seen_urls.add(url)
        records.append({**record, "url": url})
    return records


def title_key(title: str) -> str:
    without_parenthetical = re.sub(r"\([^)]*\)", " ", title.casefold())
    return " ".join(re.findall(r"[a-z0-9]+", without_parenthetical))


def slug(value: str) -> str:
    return "-".join(re.findall(r"[a-z0-9]+", value.casefold()))[:72].strip("-")


def infer_year(title: str) -> int | None:
    match = re.search(r"\b(19\d{2}|20\d{2})\b", title)
    return int(match.group(1)) if match else None


def infer_version(title: str) -> str | None:
    match = re.search(r"\b(\d+(?:st|nd|rd|th)\s+edition|version\s+\d+)\b", title, re.IGNORECASE)
    if match:
        return match.group(1)
    year = infer_year(title)
    return str(year) if year else None


def fetch_listing(url: str) -> list[dict]:
    request = Request(url, headers={"User-Agent": "ICMR-clinical-corpus-ingestion/1.0"})
    with urlopen(request, timeout=45) as response:
        html = response.read().decode("utf-8", errors="replace")
    return parse_listing(html, url)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_registry() -> list[dict]:
    if not REGISTRY_PATH.exists():
        return []
    return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))


def save_registry(registry: list[dict]):
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY_PATH.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")


def known_workflows() -> set[str]:
    workflows = set()
    entity_dir = PROCESSED / "entities"
    for path in entity_dir.glob("*.entities.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        workflows.update(
            title_key(node["name"])
            for node in data.get("nodes", [])
            if node.get("label") == "Workflow"
        )
    return workflows


def build_candidates(registry: list[dict]) -> tuple[list[dict], int, int]:
    stw_records = fetch_listing(STW_LISTING)
    guideline_records = fetch_listing(GUIDELINE_LISTING)
    covered_workflows = known_workflows()
    failed_statuses = {"download_or_processing_failed", "processing_failed", "missing_local_pdf"}
    existing_titles = {
        title_key(item.get("title", ""))
        for item in registry
        if item.get("status") not in failed_statuses
    }

    candidates = []
    seen_titles = set(existing_titles)
    skipped_covered = 0
    skipped_bundles = 0
    for record in stw_records:
        key = title_key(record["title"])
        if re.search(r"\(\s*all\s*\)$", record["title"], re.IGNORECASE):
            skipped_bundles += 1
            continue
        if key in covered_workflows or key in seen_titles:
            skipped_covered += 1
            continue
        seen_titles.add(key)
        candidates.append({**record, "source_type": "STW"})

    seen_guideline_titles = {
        title_key(item.get("title", ""))
        for item in registry
        if item.get("source_type") == "Guideline"
        and item.get("status") not in failed_statuses
    }
    for record in guideline_records:
        category = record.get("specialty", "").casefold()
        category_match = category in CLINICAL_GUIDELINE_SECTIONS
        specific_clinical_section = (
            category == "stem cell research"
            and re.search(
                r"umbilical cord blood banking|evidence based status|public awareness",
                record["title"],
                re.IGNORECASE,
            )
        ) or (
            category == "inosa"
            and re.search(r"consensus and evidence based", record["title"], re.IGNORECASE)
        )
        if not (
            CLINICAL_GUIDELINE.search(record["title"])
            or category_match
            or specific_clinical_section
        ) or EXCLUDED_GUIDELINE.search(record["title"]):
            continue
        key = title_key(record["title"])
        if re.search(r"\b2017\b.*\btreatment guidelines for antimicrobial\b", record["title"], re.IGNORECASE):
            continue
        if key in seen_guideline_titles:
            continue
        seen_guideline_titles.add(key)
        candidates.append({**record, "source_type": "Guideline"})

    candidates = [
        item for item in candidates
        if item.get("url") and urlparse(item["url"]).hostname in {"icmr.gov.in", "www.icmr.gov.in"}
    ]
    return candidates, skipped_covered, skipped_bundles


def download_pdf(url: str, destination: Path) -> str:
    request = Request(url, headers={"User-Agent": "ICMR-clinical-corpus-ingestion/1.0"})
    partial = destination.with_suffix(destination.suffix + ".part")
    try:
        with urlopen(request, timeout=90) as response, partial.open("wb") as stream:
            first = response.read(8)
            if not first.startswith(b"%PDF-"):
                raise ValueError("The official URL did not return a PDF file.")
            stream.write(first)
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                stream.write(block)
        partial.replace(destination)
        return file_sha256(destination)
    except Exception:
        if partial.exists():
            partial.unlink()
        raise


def register_and_process(registry: list[dict], candidates: list[dict]) -> tuple[int, list[str]]:
    RAW.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    checksums = {
        item.get("sha256") or item.get("checksum")
        for item in registry
        if (item.get("sha256") or item.get("checksum"))
        and item.get("status") not in {"download_or_processing_failed", "processing_failed"}
    }
    known_titles = {
        (item.get("source_type"), title_key(item.get("title", "")))
        for item in registry
        if item.get("status") not in {"download_or_processing_failed", "processing_failed"}
    }
    errors = []

    for index, candidate in enumerate(candidates, 1):
        title = candidate["title"]
        source_url = candidate["url"]
        document_id = (
            f"ICMR_{candidate['source_type']}_{slug(title)}_"
            f"{hashlib.sha256(source_url.encode('utf-8')).hexdigest()[:8]}"
        )
        destination = RAW / f"{document_id}.pdf"
        record = next(
            (item for item in registry if item.get("source_url") == source_url),
            None,
        ) or {
            "document_id": document_id,
            "title": title,
            "publisher": PUBLISHER,
            "specialty": candidate.get("specialty") or "Clinical medicine",
            "publication_year": infer_year(title),
            "version": infer_version(title),
            "source_url": source_url,
            "filename": destination.name,
            "local_path": str(destination),
            "sha256": None,
            "checksum": None,
            "page_count": None,
            "status": "downloading",
            "processing_status": "downloading",
            "source_type": candidate["source_type"],
            "authority": "Official ICMR clinical guideline",
        }
        try:
            if destination.exists():
                with destination.open("rb") as stream:
                    is_pdf = stream.read(8).startswith(b"%PDF-")
                if not is_pdf:
                    destination.unlink()
                    checksum = download_pdf(source_url, destination)
                else:
                    checksum = file_sha256(destination)
            else:
                checksum = download_pdf(source_url, destination)
            record["sha256"] = checksum
            record["checksum"] = checksum
            title_identity = (candidate["source_type"], title_key(title))
            if checksum in checksums or title_identity in known_titles:
                duplicate = next(
                    (
                        item for item in registry
                        if item.get("source_url") != source_url
                        and (
                            (item.get("sha256") or item.get("checksum")) == checksum
                            or (
                                item.get("source_type") == candidate["source_type"]
                                and title_key(item.get("title", "")) == title_key(title)
                            )
                        )
                    ),
                    None,
                )
                destination.unlink(missing_ok=True)
                if duplicate:
                    duplicate.setdefault("alternate_source_urls", [])
                    if source_url not in duplicate["alternate_source_urls"]:
                        duplicate["alternate_source_urls"].append(source_url)
                print(f"[{index}/{len(candidates)}] duplicate: {title}")
                continue

            metadata = {
                key: record[key]
                for key in ("document_id", "title", "publisher", "specialty", "publication_year",
                            "version", "source_url", "filename")
            }
            extracted = extract_pdf(destination, PROCESSED, document_metadata=metadata)
            record["page_count"] = len(extracted["pages"])
            record["status"] = "processed"
            record["processing_status"] = "processed"
            record.pop("failure_reason", None)
            if record not in registry:
                registry.append(record)
            checksums.add(checksum)
            known_titles.add((candidate["source_type"], title_key(title)))
            save_registry(registry)
            print(
                f"[{index}/{len(candidates)}] processed {title}: "
                f"{record['page_count']} pages, {len(extracted['chunks'])} text chunks"
            )
            del extracted
            time.sleep(0.1)
        except Exception as exc:
            record["status"] = "download_or_processing_failed"
            record["processing_status"] = "download_or_processing_failed"
            record["failure_reason"] = f"{type(exc).__name__}: {exc}"
            if record not in registry:
                registry.append(record)
            errors.append(f"{title} ({source_url}): {type(exc).__name__}: {exc}")
            save_registry(registry)
            print(f"[{index}/{len(candidates)}] FAILED: {title}: {type(exc).__name__}: {exc}")
    return len(candidates), errors


def refresh_existing_documents(registry: list[dict]) -> list[str]:
    errors = []
    for record in registry:
        if record.get("status") == "duplicate":
            continue
        path = Path(record.get("local_path") or (RAW / record["filename"]))
        if not path.is_absolute():
            path = ROOT / path
        if not path.exists():
            errors.append(f"Missing registered PDF: {path}")
            record["status"] = "missing_local_pdf"
            record["processing_status"] = "missing_local_pdf"
            continue
        try:
            checksum = file_sha256(path)
            record.setdefault("document_id", path.stem)
            record.setdefault("publisher", PUBLISHER)
            record.setdefault("specialty", "Multiple clinical specialties")
            record.setdefault("publication_year", infer_year(record.get("title", "")))
            record.setdefault("version", infer_version(record.get("title", "")))
            record.setdefault("source_type", "STW Volume")
            record["local_path"] = str(path)
            record["sha256"] = checksum
            record["checksum"] = checksum
            record["filename"] = path.name
            metadata = {
                key: record.get(key)
                for key in ("document_id", "title", "publisher", "specialty", "publication_year",
                            "version", "source_url", "filename")
            }
            extracted = extract_pdf(path, PROCESSED, document_metadata=metadata)
            record["page_count"] = len(extracted["pages"])
            record["status"] = "processed"
            record["processing_status"] = "processed"
            del extracted
        except Exception as exc:
            errors.append(f"{path.name}: {type(exc).__name__}: {exc}")
            record["status"] = "processing_failed"
            record["processing_status"] = "processing_failed"
        save_registry(registry)
    return errors


def main():
    parser = argparse.ArgumentParser(
        description="Discover, deduplicate, download, and process official ICMR clinical PDFs locally."
    )
    parser.add_argument(
        "--refresh-existing",
        action="store_true",
        help="Re-extract registered PDFs too, including tables and source metadata.",
    )
    args = parser.parse_args()
    registry = load_registry()
    candidates, skipped_covered, skipped_bundles = build_candidates(registry)
    print(
        f"Official ICMR candidates: {len(candidates)}; "
        f"covered STWs skipped: {skipped_covered}; aggregate STW bundles skipped: {skipped_bundles}"
    )

    _, errors = register_and_process(registry, candidates)
    if args.refresh_existing:
        errors.extend(refresh_existing_documents(registry))
    save_registry(registry)

    processed = [item for item in registry if item.get("status") == "processed"]
    print(
        f"Processed official PDFs: {len(processed)}; "
        f"pages: {sum(item.get('page_count') or 0 for item in processed)}; "
        f"failures: {len(errors)}"
    )
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
