import hashlib
import io
import json
import re
import shutil
from pathlib import Path

import pymupdf


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def split_text(text: str, max_chars: int = 900) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    chunks = []
    for start in range(0, len(text), max_chars):
        chunk = text[start:start + max_chars].strip()
        if len(chunk) >= 60:
            chunks.append(chunk)
    return chunks


def _ocr_page(page) -> str:
    if not shutil.which("tesseract"):
        return ""
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        return ""
    pixmap = page.get_pixmap(dpi=180, alpha=False)
    image = Image.open(io.BytesIO(pixmap.tobytes("png")))
    return pytesseract.image_to_string(image, config="--psm 6")


def extract_pdf(path: Path, output_dir: Path, document_metadata: dict | None = None) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(path)
    pages = []
    chunks = []
    for page_number in range(doc.page_count):
        page = doc.load_page(page_number)
        text = page.get_text("text")
        extraction_status = "text" if text.strip() else "ocr_required"
        if len(text.strip()) < 50:
            ocr_text = _ocr_page(page)
            if ocr_text.strip():
                text = ocr_text
                extraction_status = "ocr"
        tables = []
        for table in page.find_tables().tables:
            rows = [
                [_clean_cell(cell) for cell in row]
                for row in table.extract()
            ]
            rows = [row for row in rows if any(row)]
            if rows:
                table_top = table.bbox[1]
                preceding_text = "\n".join(
                    block[4].strip()
                    for block in page.get_text("blocks")
                    if len(block) > 4 and block[3] <= table_top and block[4].strip()
                )
                tables.append({
                    "bbox": list(table.bbox),
                    "preceding_text": preceding_text,
                    "rows": rows,
                })
        page_record = {
            "document_id": path.stem,
            "filename": path.name,
            "page": page_number + 1,
            "text": text,
            "extraction_status": extraction_status,
            "tables": tables,
        }
        pages.append(page_record)
        for index, chunk in enumerate(split_text(text)):
            chunks.append({
                "id": f"{path.stem}:p{page_number + 1}:c{index + 1}",
                "document_id": path.stem,
                "document_title": f"ICMR Standard Treatment Workflow - {path.stem}",
                "filename": path.name,
                "page": page_number + 1,
                "text": chunk,
                "status": "extracted",
            })
    doc.close()
    result = {
        "document": path.name,
        "checksum": sha256(path),
        "metadata": document_metadata or {},
        "pages": pages,
        "chunks": chunks,
    }
    out = output_dir / f"{path.stem}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def _clean_cell(value) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()
